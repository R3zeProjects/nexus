"""Exercise natural Q2_K and mixed Q2_K + Q6_K projections without a converter dependency."""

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
    "Q2_K": (
        "b0a047bd99e043237689b3e13505f9eb750937223e28e073e172e862156306a4",
        "3ebe87d940ffc305ca0de8be850bc4fee6594c8bc2af0f7d263e8dca8189a00e",
    ),
    "Q2_K+Q6_K": (
        "83650a6e46532ded3db85fc8272d93990a0426f4092a9ee903e1a6191890f5f5",
        "9bec9b6c5a7b80447f8fef6f6b1daa57b9f57a97274d82dae0c3584caedccd8e",
    ),
}
# Captured from S20 on each image's exact dense expansion before the
# Q2_K decoder was integrated. These are not the original F32 outputs.
# Stock v0.7.4 chooses 2211 rather than 22049 on the second token of
# "The little girl" for the all-Q2_K down projections. Keep that separate.
CASES = {
    "Q2_K": {"Once": (2501, 263), "The little girl": (471, 22049)},
    "Q2_K+Q6_K": {"Once": (2501, 263), "The little girl": (471, 577)},
}


def pack_q2(block):
    xs = struct.unpack("<256f", block)
    assert all(math.isfinite(x) and abs(x) < 1000 for x in xs)
    groups = [xs[i : i + 16] for i in range(0, 256, 16)]
    floors = [max(0.0, -min(g)) for g in groups]
    steps = [(max(0.0, max(g)) + floor) / 3 for g, floor in zip(groups, floors, strict=True)]
    halves = struct.pack("<ee", max(steps) / 15, max(floors) / 15)
    d, dm = struct.unpack("<ee", halves)
    controls = []
    codes = []
    dense = []
    for group, delta, bound in zip(groups, steps, floors, strict=True):
        s = min(15, round(delta / d)) if d else 0
        m = min(15, round(bound / dm)) if dm else 0
        controls.append(s + 16 * m)
        unit, base = s * d, m * dm
        for x in group:
            q = min(3, max(0, round((x + base) / unit))) if unit else 0
            codes.append(q)
            dense.append(q * unit - base)
    low = bytes(
        sum(codes[start + i + g * 32] * (4**g) for g in range(4)) for start in (0, 128) for i in range(32)
    )
    return bytes(controls) + low + halves, struct.pack("<256f", *dense)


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
        code = 14 if mixed and len(names) % 2 else 10
        struct.pack_into("<IQ", index, offset, code if convert else 0, len(packed))
        offset += 12
        if not convert:
            packed += data[origin : origin + length]
            continue
        assert dims == (768, 288)
        names.append(name)
        for pos in range(origin, origin + length, 1024):
            block = data[pos : pos + 1024]
            payload, expanded = pack_q2(block) if code == 10 else pack_q6(block)
            packed += payload
            dense[pos : pos + 1024] = expanded
            count += 1
    assert offset == 727058 and count == 5184
    assert names == [f"blk.{i}.ffn_down.weight" for i in range(6)]
    assert start + len(packed) == len(data) - count * (1024 - 84) + (2592 * 126 if mixed else 0)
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
            a, b = transform(args.model.read_bytes(), label == "Q2_K+Q6_K")
            packed.write_bytes(a)
            dense.write_bytes(b)
            del a, b
            assert (digest(packed), digest(dense)) == pins
            if args.previous_worker:
                previous(args.previous_worker, args.previous_sha256, args.model, packed)
            for mode in ("direct", "staged"):
                result = verify(args.worker, args.sha256, mode, packed, True, cases=CASES[label])
                assert result == verify(args.worker, args.sha256, mode, dense, False, cases=CASES[label])
                print(
                    json.dumps(
                        {
                            "layout": label,
                            "profile": mode,
                            "matched_expanded": len(result),
                            "cancel_next": "PASS",
                        }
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
                "q2_k": PINS["Q2_K"][0],
                "q2_k+q6_k": PINS["Q2_K+Q6_K"][0],
                "rollback_s20": "PASS" if args.previous_worker else "NOT RUN",
            }
        )
    )


if __name__ == "__main__":
    main()
