"""Exercise natural Q6_K and mixed Q4_K + Q6_K projections without a converter dependency."""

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
# worker checks are fixed by S17. No model metadata is evaluated.
control = runpy.run_path(str(Path(__file__).with_name("verify_titan_q4k.py")))
TRAINED = control["TRAINED"]
pack_q4, digest, previous, verify = (control[key] for key in ("quantize", "digest", "previous", "verify"))
PINS = {
    "Q6_K": (
        "8c1e99801ee49e3d5195e2a7638539c004292b4a535e9d09aed171d07a9f6403",
        "c18881ace300a9c616b59630b1e36faea65e52e624af762a32f0574efd7ff233",
    ),
    "Q4_K+Q6_K": (
        "4424483e40b9d839bbb522d5e3ea9d4e25dcc7a1ef8ea98ff4a3f0b1b5ef0c7c",
        "e3ae8b4b73fe89ea73a0fd4316985c0a8795dd101c72724ae8dc279b75180586",
    ),
}
# The two independent expanded S17 references happen to agree on these four cases.
CASES = {"Once": (2501, 263), "The little girl": (471, 1407)}


def pack_q6(block):
    """Test-only 16-value signed group scales; this is not a production quantizer."""
    xs = struct.unpack("<256f", block)
    assert all(math.isfinite(x) and abs(x) < 1000 for x in xs)
    groups = [xs[i : i + 16] for i in range(0, 256, 16)]
    steps = [max(group, key=abs) / -32 for group in groups]
    half = struct.pack("<e", max(steps, key=abs) / -128)
    (d,) = struct.unpack("<e", half)
    factors = [max(-128, min(127, round(x / d))) if d else 0 for x in steps]
    codes = []
    dense = []
    for group, factor in zip(groups, factors, strict=True):
        unit = d * factor
        for x in group:
            code = max(-32, min(31, round(x / unit))) if unit else 0
            codes.append(code + 32)
            dense.append(unit * code)
    low = bytes(
        codes[base + i] % 16 + 16 * (codes[base + i + 64] % 16) for base in (0, 128) for i in range(64)
    )
    high = bytes(
        sum((codes[base + i + plane * 32] // 16) << (2 * plane) for plane in range(4))
        for base in (0, 128)
        for i in range(32)
    )
    payload = low + high + struct.pack("<16b", *factors) + half
    return payload, struct.pack("<256f", *dense)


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
        code = 12 if mixed and len(names) % 2 == 0 else 14
        struct.pack_into("<IQ", index, offset, code if convert else 0, len(packed))
        offset += 12
        if not convert:
            packed += data[origin : origin + length]
            continue
        assert dims == (768, 288)
        names.append(name)
        for pos in range(origin, origin + length, 1024):
            block = data[pos : pos + 1024]
            payload, expanded = pack_q4(block) if code == 12 else pack_q6(block)
            packed += payload
            dense[pos : pos + 1024] = expanded
            count += 1
    assert offset == 727058 and count == 5184
    assert names == [f"blk.{i}.ffn_down.weight" for i in range(6)]
    assert start + len(packed) == len(data) - count * (1024 - 210) - (2592 * 66 if mixed else 0)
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
            a, b = transform(args.model.read_bytes(), label == "Q4_K+Q6_K")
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
                "q6_k": PINS["Q6_K"][0],
                "q4_k+q6_k": PINS["Q4_K+Q6_K"][0],
                "rollback_s17": "PASS" if args.previous_worker else "NOT RUN",
            }
        )
    )


if __name__ == "__main__":
    main()
