"""Exercise natural Q3_K and mixed Q3_K + Q6_K projections without a converter dependency."""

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
    "Q3_K": (
        "5271d0ba59ffdf46756df967c6cae413d85de571d9877ddc63401107bd2f5b0a",
        "0e13bb750beb986f0c7c55bc391b0e1f1f36449baea90f4cc8e36161a371d271",
    ),
    "Q3_K+Q6_K": (
        "0fa37c4b6528d7ea2f4be111b6bce4e3e03bc4f11f79a838631eb549df05eb3e",
        "c3b50f7b4f38970355144117b52329b365c35a3978a33d6aef5f49788e48f9d4",
    ),
}
# The two independent expanded S19 references happen to agree on these four cases.
CASES = {"Once": (2501, 263), "The little girl": (471, 1407)}


def pack_q3(block):
    """A fixture encoder with signed offsets for the two different three-bit fields."""
    xs = struct.unpack("<256f", block)
    assert all(math.isfinite(x) and abs(x) < 1000 for x in xs)
    groups = [xs[i : i + 16] for i in range(0, 256, 16)]
    targets = [max(group, key=abs) / -4 for group in groups]
    half = struct.pack("<e", max(targets, key=abs) / -32)
    (d,) = struct.unpack("<e", half)
    s = [max(-32, min(31, round(x / d))) + 32 if d else 32 for x in targets]
    codes = []
    dense = []
    for group, factor in zip(groups, s, strict=True):
        unit = d * (factor - 32)
        for x in group:
            q = max(-4, min(3, round(x / unit))) if unit else 0
            codes.append(q + 4)
            dense.append(unit * q)
    mask = bytes(sum((codes[i + 32 * g] // 4) << g for g in range(8)) for i in range(32))
    low = bytes(
        sum((codes[part + i + 32 * g] % 4) << (2 * g) for g in range(4))
        for part in (0, 128)
        for i in range(32)
    )
    fields = bytes(
        [s[i] % 16 + 16 * (s[i + 8] % 16) for i in range(8)]
        + [sum((s[i + 4 * g] // 16) << (2 * g) for g in range(4)) for i in range(4)]
    )
    return mask + low + fields + half, struct.pack("<256f", *dense)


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
        code = 14 if mixed and len(names) % 2 else 11
        struct.pack_into("<IQ", index, offset, code if convert else 0, len(packed))
        offset += 12
        if not convert:
            packed += data[origin : origin + length]
            continue
        assert dims == (768, 288)
        names.append(name)
        for pos in range(origin, origin + length, 1024):
            block = data[pos : pos + 1024]
            payload, expanded = pack_q3(block) if code == 11 else pack_q6(block)
            packed += payload
            dense[pos : pos + 1024] = expanded
            count += 1
    assert offset == 727058 and count == 5184
    assert names == [f"blk.{i}.ffn_down.weight" for i in range(6)]
    assert start + len(packed) == len(data) - count * (1024 - 110) + (2592 * 100 if mixed else 0)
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
            a, b = transform(args.model.read_bytes(), label == "Q3_K+Q6_K")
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
                "q3_k": PINS["Q3_K"][0],
                "q3_k+q6_k": PINS["Q3_K+Q6_K"][0],
                "rollback_s19": "PASS" if args.previous_worker else "NOT RUN",
            }
        )
    )


if __name__ == "__main__":
    main()
