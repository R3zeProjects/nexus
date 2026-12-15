"""S12–S19: generated exact controls, independent of any external model."""

import runpy
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

base = Path(__file__).resolve().parents[1]
vocabulary = runpy.run_path(str(base / "chat/models.py"))["fixture"]


def string(name):
    raw = name.encode("ascii")
    return struct.pack("<Q", len(raw)) + raw


def fixture(kind="quant", *, storage=8):
    if storage not in (2, 3, 6, 7, 8, 10, 11, 12, 13, 14):
        raise ValueError("unsupported fixture kind")
    # Reuse the S4 byte vocabulary and S11 literal chat name, not their tensor data.
    source = vocabulary(context=256)
    marker = string("token_embd.weight")
    assert source.count(marker) == 1
    index = source[: source.index(marker)]
    # S18 exercises a truly 256-wide projection and the other eight matrix routes.
    # The invalid norm variant uses a full 256-element vector (not a short packet).
    width = 256 if storage in (10, 11, 12, 13, 14) and kind == "norm" else 32
    hidden = 256 if storage in (10, 11, 12, 13, 14) else 32
    for key in ("embedding_length", "rope.dimension_count", "feed_forward_length"):
        old = string("llama." + key) + struct.pack("<II", 4, 2)
        assert index.count(old) == 1
        index = index.replace(
            old, old[:-4] + struct.pack("<I", hidden if key == "feed_forward_length" else width)
        )
    weights = bytearray()
    for name in (
        "token_embd",
        "output",
        "output_norm",
        "blk.0.attn_norm",
        "blk.0.ffn_norm",
        "blk.0.attn_q",
        "blk.0.attn_k",
        "blk.0.attn_v",
        "blk.0.attn_output",
        "blk.0.ffn_gate",
        "blk.0.ffn_up",
        "blk.0.ffn_down",
    ):
        columns = hidden if name == "blk.0.ffn_down" else width
        rows = hidden if name in ("blk.0.ffn_up", "blk.0.ffn_gate") else width
        if name in ("token_embd", "output"):
            rows = 261
        if name.endswith("norm"):
            rows = 1
        if kind == "shape" and name == "blk.0.ffn_down":
            rows = 31
        code = storage if rows != 1 and kind != "dense" else 0
        if kind == "mixed" and name not in ("output", "token_embd"):
            code = 8 if storage in (2, 3, 6, 7) and name in ("blk.0.attn_k", "blk.0.ffn_up") else 0
            if storage in (3, 6, 7) and name in ("blk.0.attn_v", "blk.0.ffn_gate"):
                code = 2
            if storage in (6, 7) and name in ("blk.0.attn_q", "blk.0.attn_output"):
                code = 3
            if storage == 7 and name == "blk.0.ffn_down":
                code = 6
        if storage in (10, 11, 12, 13, 14):
            code = storage if name == "blk.0.ffn_down" and kind != "dense" else 0
            if kind == "mixed" and name != "blk.0.ffn_down":
                code = {
                    "token_embd": 7,
                    "output": 6,
                    "blk.0.attn_q": 3,
                    "blk.0.attn_k": 8,
                    "blk.0.attn_v": 2,
                    "blk.0.attn_output": 3,
                    "blk.0.ffn_gate": 2,
                    "blk.0.ffn_up": 8,
                }.get(name, 0)
        if kind == "norm" and name == "output_norm":
            code = storage
        if kind == "other" and name == "blk.0.attn_k":
            code = 9 if storage == 8 else 20
        weights += b"\0" * (-len(weights) % 32)
        shape = struct.pack("<IQ", 1, columns) if rows == 1 else struct.pack("<IQQ", 2, columns, rows)
        index += string(name + ".weight") + shape + struct.pack("<IQ", code, len(weights))
        for row in range(rows):
            scale = 1.0 if rows == 1 else 0.25
            codes = [1 if rows == 1 else 0] * columns
            if name == "token_embd":
                codes[0] = 4
            elif name == "output":
                codes[0] = 4 if row == 260 else -1
                if kind == "bad" and row == 260 and storage not in (10, 11, 12, 13, 14):
                    scale = float("inf")
            elif rows == 32 or (storage in (10, 11, 12, 13, 14) and rows != 1):
                codes[row % columns] = 1
                if columns == 256 and rows == 32:
                    codes[row + 224] = 2
            if code == 10:
                # Both affine fields are 1. Logical weights are 0,1,2 times scale.
                step = float("inf") if kind == "bad" and row == 31 else scale
                minimum = float("nan") if kind == "bad-offset" and row == 31 else scale
                shifted = [x + 1 for x in codes]
                pairs = bytes(
                    sum(shifted[start + j + 32 * g] << (2 * g) for g in range(4))
                    for start in (0, 128)
                    for j in range(32)
                )
                weights += bytes([0x11] * 16) + pairs + struct.pack("<ee", step, minimum)
            elif code == 11:
                # Signed six-bit offsets +1/-1. Both non-negative and
                # negative codes produce the same dense values as the control.
                step = float("inf") if kind == "bad" and row == 31 else scale
                factors = [1, -1] * 8
                shifted = [4 + v * factors[i // 16] for i, v in enumerate(codes)]
                mask = bytes(sum((shifted[j + 32 * g] // 4) << g for g in range(8)) for j in range(32))
                low = bytes(
                    sum((shifted[part + j + 32 * g] % 4) << (2 * g) for g in range(4))
                    for part in (0, 128)
                    for j in range(32)
                )
                # Biased scale codes 33 and 31.
                fields = bytes([0x11, 0xFF] * 4 + [0xAA, 0x55] * 2)
                weights += mask + low + fields + struct.pack("<e", step)
            elif code == 14:
                # Signed scale alternates every sixteen positions. Invert the
                # logical code at the same time to preserve the dense control.
                step = float("inf") if kind == "bad" and row == 31 else scale
                factors = [1, -1] * 8
                shifted = [32 + x * factors[i // 16] for i, x in enumerate(codes)]
                lows = bytes(
                    shifted[i + j] % 16 + 16 * (shifted[i + j + 64] % 16) for i in (0, 128) for j in range(64)
                )
                highs = bytes(
                    sum((shifted[i + j + plane * 32] // 16) << (2 * plane) for plane in range(4))
                    for i in (0, 128)
                    for j in range(32)
                )
                weights += lows + highs + struct.pack("<16be", *factors, step)
            elif code in (12, 13):
                # All eight scale/min codes equal one. Include both halves of each pair.
                step = float("inf") if kind == "bad" and row == 31 else scale
                bias = 17 if code == 13 else 1
                minimum = float("nan") if kind == "bad-offset" and row == 31 else scale * bias
                shifted = [v + bias for v in codes]
                high = b""
                if code == 13:
                    high = bytes(
                        sum((shifted[g * 32 + lane] // 16) << g for g in range(8)) for lane in range(32)
                    )
                pairs = bytes(
                    shifted[g + i] % 16 + 16 * (shifted[g + i + 32] % 16)
                    for g in range(0, 256, 64)
                    for i in range(32)
                )
                weights += struct.pack("<ee", step, minimum) + bytes([1] * 8 + [17] * 4) + high + pairs
            elif code == 2:
                # The two halves occupy the low and high nibbles; every value is exact.
                pairs = bytes(codes[j] + 8 + 16 * (codes[j + 16] + 8) for j in range(16))
                weights += struct.pack("<e", scale) + pairs
            elif code == 3:
                # Codes in [4,9]. A nonzero offset is required to reproduce the same matrix.
                pairs = bytes(codes[j] + 5 + 16 * (codes[j + 16] + 5) for j in range(16))
                offset = -5.0 if rows == 1 else -1.25
                if kind == "bad-offset" and name == "output" and row == 260:
                    offset = float("nan")
                weights += struct.pack("<ee", scale, offset) + pairs
            elif code == 6:
                high = sum(1 << i for i, value in enumerate(codes) if value >= 0)
                pairs = bytes(codes[j] % 16 + 16 * (codes[j + 16] % 16) for j in range(16))
                weights += struct.pack("<eI", scale, high) + pairs
            elif code == 7:
                shifted = [value + 15 for value in codes]
                high = sum(1 << i for i, value in enumerate(shifted) if value >= 16)
                pairs = bytes(shifted[j] % 16 + 16 * (shifted[j + 16] % 16) for j in range(16))
                offset = -15.0 if rows == 1 else -3.75
                if kind == "bad-offset" and name == "output" and row == 260:
                    offset = float("nan")
                weights += struct.pack("<eeI", scale, offset, high) + pairs
            elif code == 20:
                weights += bytes(18)
            elif code == 9:
                weights += bytes(36)
            elif code == 8:
                weights += struct.pack("<e32b", scale, *codes)
            else:
                weights += struct.pack(f"<{columns}f", *(scale * value for value in codes))
    return index + bytes(-len(index) % 32) + weights


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        layout = {
            "q4": 2,
            "q41": 3,
            "q5": 6,
            "q51": 7,
            "q2k": 10,
            "q3k": 11,
            "q4k": 12,
            "q5k": 13,
            "q6k": 14,
        }.get(sys.argv[2] if len(sys.argv) > 2 else "", 8)
        for variant in ("dense", "quant", "mixed", "norm", "other", "shape", "bad"):
            (Path(folder) / (variant + ".gguf")).write_bytes(fixture(variant, storage=layout))
        if layout in (3, 7, 10, 12, 13):
            (Path(folder) / "bad-offset.gguf").write_bytes(fixture("bad-offset", storage=layout))
        subprocess.run([sys.argv[1], folder, *sys.argv[2:]], check=True, timeout=90)
