"""Installed Q4_0 smoke. Uses the pinned stories260K image only. No model download."""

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
    scale = f32((dominant if dominant else 0.0) / -8.0)
    inverse = f32(1 / scale) if scale else 0.0
    codes = [min(15, int(f32(f32(value * inverse) + 8.5))) for value in values]
    assert min(codes) >= 0
    half = pack("e", scale)
    (stored,) = struct.unpack("<e", half)
    pairs = bytes(codes[i] + 16 * codes[i + 16] for i in range(16))
    return half + pairs, pack("32f", *(stored * (x - 8) for x in codes))


PACKED = "b4163279daf9f719421f27e91a658936119c70ad7ad1455267bc98b0165e105e"
EXPANDED = "dd442bd61ec187dea943b447bba5a774f7736329ef35411647677f1da1007405"
# Greedy IDs from an independent CPU reference on these exact packed weights.
CASES = {
    "Once upon a time": (432, 383, 286, 261, 376, 298, 315, 421),
    "Once": (407, 261, 378, 432, 383, 286, 261, 376),
    "X": (382, 276, 298, 414, 299, 267, 265, 282),
    "The little girl": (395, 317, 286, 273, 421, 433, 299, 322),
}


if __name__ == "__main__":
    # A sibling script remains available under Python -I without modifying sys.path.
    driver = runpy.run_path(str(Path(__file__).resolve().with_name("verify_titan_q8.py")))
    driver["main"](code=2, encode=quantize, packed_sha=PACKED, dense_sha=EXPANDED, cases=CASES)
