"""Exercise natural Q5_K and mixed Q5_K + Q6_K projections without a converter dependency."""

import argparse
import hashlib
import json
import math
import os
import runpy
import struct
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

import nexus_simple

# The sibling fixture, not a library dependency. Its codes and previous
# worker checks are fixed by S18. No model metadata is evaluated.
control = runpy.run_path(str(Path(__file__).with_name("verify_titan_q6k.py")))
TRAINED = control["TRAINED"]
pack_q6, digest, previous, verify = (control[key] for key in ("pack_q6", "digest", "previous", "verify"))
PINS = {
    "Q5_K": (
        "aa3ec9eaeecc5be757424dfbeb842638754a759a4a88e3600e452de686ffea0e",
        "dc48ca669910578d8c874ea2ffd85079140ca7e21736a28eb7a82b5e6b5aeff1",
    ),
    "Q5_K+Q6_K": (
        "e88892f6218062ee2e3d22d53fb643a6487716a4133f256e023b307e207e235f",
        "aa92104ec44903aef84c5c55178c7589811f323b9ec892806e5c21162d03b837",
    ),
}
# The two independent expanded S18 references happen to agree on these four cases.
CASES = {"Once": (2501, 263), "The little girl": (471, 1407)}


def pack_q5(block):
    xs = struct.unpack("<256f", block)
    assert all(math.isfinite(x) and abs(x) < 1000 for x in xs)
    groups = [xs[i : i + 32] for i in range(0, 256, 32)]
    offsets = [max(0.0, -min(group)) for group in groups]
    steps = [(max(0.0, max(group)) + m) / 31 for group, m in zip(groups, offsets, strict=True)]
    coeffs = struct.pack("<ee", max(steps) / 63, max(offsets) / 63)
    d, dm = struct.unpack("<ee", coeffs)

    def factors(values, scale):
        return [min(63, round(x / scale)) if scale else 0 for x in values]

    s = factors(steps, d)
    t = factors(offsets, dm)
    fields = bytes(
        [s[i] + 64 * (s[i + 4] // 16) for i in range(4)]
        + [t[i] + 64 * (t[i + 4] // 16) for i in range(4)]
        + [s[i] % 16 + 16 * (t[i] % 16) for i in range(4, 8)]
    )
    codes = []
    dense = []
    for group, scale, minimum in zip(groups, s, t, strict=True):
        a = d * scale
        b = dm * minimum
        for x in group:
            v = min(31, max(0, round((x + b) / a))) if a else 0
            codes.append(v)
            dense.append(v * a - b)
    high = bytes(sum((codes[32 * g + j] // 16) << g for g in range(8)) for j in range(32))
    pairs = bytes(
        codes[i + j] % 16 + 16 * (codes[i + j + 32] % 16) for i in range(0, 256, 64) for j in range(32)
    )
    return coeffs + fields + high + pairs, struct.pack("<256f", *dense)


def transform(data, mixed):
    if not __debug__ or hashlib.sha256(data).hexdigest() != TRAINED:
        raise ValueError("requires the pinned 15M F32 test image")
    offset = 723724
    start = 727072
    index = bytearray(data[:start])
    dense = bytearray(data)
    packed = bytearray()
    names = []
    count = 0
    for _ in range(57):
        (size,) = struct.unpack_from("<Q", data, offset)
        offset += 8
        name = data[offset : offset + size].decode("ascii")
        offset += size
        (rank,) = struct.unpack_from("<I", data, offset)
        offset += 4
        dims = struct.unpack_from("<" + "Q" * rank, data, offset)
        offset += 8 * rank
        kind, at = struct.unpack_from("<IQ", data, offset)
        assert kind == 0 and rank in (1, 2) and at % 32 == 0
        origin = start + at
        length = 4 * math.prod(dims)
        assert len(packed) % 32 == 0
        convert = name.endswith(".ffn_down.weight")
        code = 14 if mixed and len(names) % 2 else 13
        struct.pack_into("<IQ", index, offset, code if convert else 0, len(packed))
        offset += 12
        if not convert:
            packed += data[origin : origin + length]
            continue
        assert dims == (768, 288)
        names.append(name)
        for pos in range(origin, origin + length, 1024):
            block = data[pos : pos + 1024]
            payload, expanded = pack_q5(block) if code == 13 else pack_q6(block)
            packed += payload
            dense[pos : pos + 1024] = expanded
            count += 1
    assert offset == 727058 and count == 5184
    assert names == [f"blk.{i}.ffn_down.weight" for i in range(6)]
    assert start + len(packed) == len(data) - count * (1024 - 176) + (2592 * 34 if mixed else 0)
    return bytes(index + packed), bytes(dense)


def main():
    if not (__debug__ and sys.flags.isolated and sys.platform == "linux" and "PYTHONPATH" not in os.environ):
        raise RuntimeError("requires an isolated Linux python -I outside the checkout without PYTHONPATH")
    root = Path(__file__).resolve().parents[1]
    assert not Path.cwd().resolve().is_relative_to(root)
    assert Path(nexus_simple.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--worker", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--previous-worker", type=Path)
    parser.add_argument("--previous-sha256")
    args = parser.parse_args()
    assert (args.previous_worker is None) == (args.previous_sha256 is None)
    assert args.worker.is_absolute() and args.model.is_absolute()
    assert args.model.stat().st_size == 98357920 and digest(args.worker) == args.sha256
    assert version("nexus_simple") == nexus_simple.__version__
    for label, pins in PINS.items():
        with tempfile.TemporaryDirectory() as folder:
            packed = Path(folder) / f"{label}.gguf"
            dense = Path(folder) / f"{label} expanded.gguf"
            a, b = transform(args.model.read_bytes(), label == "Q5_K+Q6_K")
            packed.write_bytes(a)
            dense.write_bytes(b)
            del a, b
            assert (digest(packed), digest(dense)) == pins
            if args.previous_worker:
                previous(args.previous_worker, args.previous_sha256, args.model, packed)
            for mode in ("direct", "staged"):
                result = verify(args.worker, args.sha256, mode, packed, True, cases=CASES)
                assert result == verify(args.worker, args.sha256, mode, dense, False, cases=CASES)
                print(
                    json.dumps(
                        {"layout": label, "profile": mode, "matched": len(result), "cancel_next": "PASS"}
                    )
                )
            if args.previous_worker:
                previous(args.previous_worker, args.previous_sha256, args.model, packed)
            assert (digest(packed), digest(dense)) == pins
    assert "nexus_simple.native_engine" not in sys.modules
    assert digest(args.model) == TRAINED and digest(args.worker) == args.sha256
    print(
        json.dumps(
            {
                "version": nexus_simple.__version__,
                "worker": args.sha256,
                "q5_k": PINS["Q5_K"][0],
                "q5_k+q6_k": PINS["Q5_K+Q6_K"][0],
                "rollback_s18": "PASS" if args.previous_worker else "NOT RUN",
            }
        )
    )


if __name__ == "__main__":
    main()
