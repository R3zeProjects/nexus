"""Installed Q4_1 smoke. Uses the pinned stories260K image only. No model download."""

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
    step = f32(f32(max(values) - lo) / 15.0)
    inverse = f32(1 / step) if step else 0.0
    codes = [min(15, int(f32(f32(f32(x - lo) * inverse) + 0.5))) for x in values]
    assert min(codes) >= 0
    header = pack("ee", step, lo)
    d, m = struct.unpack("<ee", header)
    pairs = bytes(codes[i] + 16 * codes[i + 16] for i in range(16))
    return header + pairs, pack("32f", *(d * x + m for x in codes))


PACKED = "e03ceea6e5040cde4e60fe12ab44a4a5d4917223fe7b9a2108bcf6f9dfc64205"
EXPANDED = "9fc48cd68cef3837d32c1eefb6a0a4c039f3ede9b83498213017f9ecac103b5c"
# Greedy IDs from an independent CPU reference on these exact packed weights.
CASES = {
    "Once upon a time": (432, 383, 286, 261, 376, 298, 315, 421),
    "Once": (407, 261, 378, 432, 383, 286, 261, 376),
    "X": (286, 261, 376, 268, 414, 422, 395, 274),
    "The little girl": (395, 317, 286, 273, 421, 433, 299, 322),
}


if __name__ == "__main__":
    # A sibling script remains available under Python -I without modifying sys.path.
    driver = runpy.run_path(str(Path(__file__).resolve().with_name("verify_titan_q8.py")))
    driver["main"](code=3, encode=quantize, packed_sha=PACKED, dense_sha=EXPANDED, cases=CASES)
