"""S12–S16: generated exact controls, independent of any external model."""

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
    if storage not in (2, 3, 6, 7, 8):
        raise ValueError("unsupported fixture kind")
    # Reuse the S4 byte vocabulary and S11 literal chat name, not their tensor data.
    source = vocabulary(context=256)
    marker = string("token_embd.weight")
    assert source.count(marker) == 1
    index = source[: source.index(marker)]
    for key in ("embedding_length", "rope.dimension_count", "feed_forward_length"):
        old = string("llama." + key) + struct.pack("<II", 4, 2)
        assert index.count(old) == 1
        index = index.replace(old, old[:-4] + struct.pack("<I", 32))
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
        rows = 261 if name in ("token_embd", "output") else 1 if name.endswith("norm") else 32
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
        if kind == "norm" and name == "output_norm":
            code = storage
        if kind == "other" and name == "blk.0.attn_k":
            code = 9 if storage == 8 else 20
        weights += b"\0" * (-len(weights) % 32)
        shape = struct.pack("<IQ", 1, 32) if rows == 1 else struct.pack("<IQQ", 2, 32, rows)
        index += string(name + ".weight") + shape + struct.pack("<IQ", code, len(weights))
        for row in range(rows):
            scale = 1.0 if rows == 1 else 0.25
            codes = [1] * 32 if rows == 1 else [0] * 32
            if name == "token_embd":
                codes[0] = 4
            elif name == "output":
                codes[0] = 4 if row == 260 else -1
                if kind == "bad" and row == 260:
                    scale = float("inf")
            elif rows == 32:
                codes[row] = 1
            if code == 2:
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
                weights += struct.pack("<32f", *(scale * value for value in codes))
    return index + bytes(-len(index) % 32) + weights


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        layout = {"q4": 2, "q41": 3, "q5": 6, "q51": 7}.get(sys.argv[2] if len(sys.argv) > 2 else "", 8)
        for variant in ("dense", "quant", "mixed", "norm", "other", "shape", "bad"):
            (Path(folder) / (variant + ".gguf")).write_bytes(fixture(variant, storage=layout))
        if layout in (3, 7):
            (Path(folder) / "bad-offset.gguf").write_bytes(fixture("bad-offset", storage=layout))
        subprocess.run([sys.argv[1], folder, *sys.argv[2:]], check=True, timeout=90)
