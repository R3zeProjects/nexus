"""Installed Q5_0 smoke. Uses the pinned stories260K image only. No model download."""

import math
import runpy
import struct
from pathlib import Path


def pack(fmt, *values):
    return struct.pack("<" + fmt, *values)


def f32(value):
    return struct.unpack("<f", pack("f", value))[0]


def quantize(block):
    # Trusted fixture only. A tie picks the first occurrence, including sign.
    values = struct.unpack("<32f", block)
    assert all(math.isfinite(v) and abs(v) <= 1000 for v in values)
    dominant = max(values, key=abs)
    scale = f32((dominant if dominant else 0.0) / -16.0)
    inverse = f32(1 / scale) if scale else 0.0
    codes = [min(31, int(f32(f32(value * inverse) + 16.5))) for value in values]
    assert min(codes) >= 0
    half = pack("e", scale)
    (stored,) = struct.unpack("<e", half)
    plane = sum((v // 16) * (1 << j) for j, v in enumerate(codes))
    pairs = bytes(codes[i] % 16 + 16 * (codes[i + 16] % 16) for i in range(16))
    return half + pack("I", plane) + pairs, pack("32f", *(stored * (x - 16) for x in codes))


PACKED = "e63abc2c25c8a756d6f72de0a484467e852ac295eebcb4ac7c8864bcbb794ecc"
EXPANDED = "4b12dbe1609e897b3292cd6427e6b1c57e2bafa1bdfac6b1c7f569178adb623f"
# S14 CPU, exact F32 expansion of these bytes. The external packed path differs on X.
CASES = {
    "Once upon a time": (432, 383, 286, 261, 376, 298, 315, 421),
    "Once": (407, 261, 378, 432, 383, 286, 261, 376),
    "X": (286, 261, 376, 298, 315, 421, 395, 317),
    "The little girl": (395, 317, 263, 377, 267, 265, 282, 295),
}


if __name__ == "__main__":
    # A sibling script remains available under Python -I without modifying sys.path.
    driver = runpy.run_path(str(Path(__file__).resolve().with_name("verify_titan_q8.py")))
    driver["main"](code=6, encode=quantize, packed_sha=PACKED, dense_sha=EXPANDED, cases=CASES)
