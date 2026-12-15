"""Installed Q5_1 smoke. Uses the pinned stories260K image only. No model download."""

import math
import runpy
import struct
from pathlib import Path


def pack(fmt, *values):
    return struct.pack("<" + fmt, *values)


def f32(value):
    return struct.unpack("<f", pack("f", value))[0]


def quantize(block):
    values = struct.unpack("<32f", block)
    assert all(math.isfinite(v) and abs(v) <= 1000 for v in values)
    lo = min(values)
    step = f32(f32(max(values) - lo) / 31.0)
    inverse = f32(1 / step) if step else 0.0
    codes = [int(f32(f32(f32(x - lo) * inverse) + 0.5)) for x in values]
    assert min(codes) >= 0 and max(codes) <= 31
    header = pack("ee", step, lo)
    d, m = struct.unpack("<ee", header)
    upper = sum((v // 16) << j for j, v in enumerate(codes))
    pairs = bytes(codes[i] % 16 + 16 * (codes[i + 16] % 16) for i in range(16))
    return header + pack("I", upper) + pairs, pack("32f", *(d * x + m for x in codes))


PACKED = "41e77a2b1fe330804ad0b1f230b8ded1a337a82ef6ada7886a5a24d91333a338"
EXPANDED = "84458dce2115193dd4cc3b75ebe58b4f38db014be1d386ed25a3ae55d5e0b98e"
# S15 CPU on a separate F32 expansion; old packed CPU agrees on this corpus.
CASES = {
    "Once upon a time": (432, 383, 286, 261, 376, 298, 315, 421),
    "Once": (407, 261, 378, 432, 383, 286, 261, 376),
    "X": (417, 411, 424, 286, 261, 370, 432, 352),
    "The little girl": (395, 317, 286, 337, 299, 322, 265, 282),
}


if __name__ == "__main__":
    # A sibling script remains available under Python -I without modifying sys.path.
    driver = runpy.run_path(str(Path(__file__).resolve().with_name("verify_titan_q8.py")))
    driver["main"](code=7, encode=quantize, packed_sha=PACKED, dense_sha=EXPANDED, cases=CASES)
