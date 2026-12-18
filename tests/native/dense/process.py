"""S23. Installed layout-only operation: no implicit Qwen inference."""

from __future__ import annotations

import runpy
import struct
import sys
import tempfile
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
bpe = runpy.run_path(str(HERE / "qwen2/process.py"))
ask, require = bpe["ask"], bpe["require"]
MODE = "--qwen2-layout"


def fixture(separate=True, *, context=37, pre="qwen2"):
    def pack(fmt, *args):
        return struct.pack("<" + fmt, *args)

    def string(text):
        b = text.encode()
        return pack("Q", len(b)) + b

    data = bpe["fixture"](pre=pre)
    end = data.index(string("w") + pack("IQIQ", 1, 1, 0, 0))
    meta = data[24:end]
    for key, value in [
        ("embedding_length", 32),
        ("feed_forward_length", 64),
        ("block_count", 1),
        ("context_length", context),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 2),
    ]:
        meta += string("qwen2." + key) + pack("II", 4, value)
    for key, value in [("attention.layer_norm_rms_epsilon", 1e-6), ("rope.freq_base", 1e6)]:
        meta += string("qwen2." + key) + pack("If", 6, value)

    entries = [
        ("blk.0.attn_norm.weight", [32], 0),
        ("blk.0.attn_q.weight", [32, 32], 0),
        ("blk.0.attn_k.weight", [32, 16], 0),
        ("blk.0.attn_v.weight", [32, 16], 0),
        ("blk.0.attn_q.bias", [32], 0),
        ("blk.0.attn_k.bias", [16], 0),
        ("blk.0.attn_v.bias", [16], 0),
        ("blk.0.attn_output.weight", [32, 32], 0),
        ("blk.0.ffn_norm.weight", [32], 0),
        ("blk.0.ffn_gate.weight", [32, 64], 0),
        ("blk.0.ffn_up.weight", [32, 64], 0),
        ("blk.0.ffn_down.weight", [64, 32], 0),
        ("token_embd.weight", [32, 265], 2),
        ("output_norm.weight", [32], 0),
    ]
    if separate:
        entries.insert(0, ("output.weight", [32, 265], 8))
    header = b"GGUF" + pack("IQQ", 3, len(entries), 19) + meta
    payload, logical, checks = b"", b"", []
    for i, (name, shape, code) in enumerate(entries):
        payload += b"\xfc" * (-len(payload) % 32)
        header += string(name) + pack("I", len(shape))
        header += pack("Q" * len(shape), *shape) + pack("IQ", code, len(payload))
        n = {0: 4 * shape[0], 2: 18, 8: 34}[code] * (shape[1] if len(shape) > 1 else 1)
        body = bytes((j + 17 * i) % 256 for j in range(n))
        checks.append(zlib.crc32(body))
        payload += body
        logical += body
    return header + bytes(-len(header) % 32) + payload, logical, checks


def plan(exe, model):
    for separate in (False, True):
        data, logical, checks = fixture(separate)
        model.write_bytes(data)
        row = ask(exe, [MODE, model, "--positions", "37"])
        require(row["event"] == "result" and row["protocol"] == "titan-qwen2-layout/1", "protocol")
        require(row["profile"] == "qwen2-dense-cpu/1" and row["generation"] is False, "scope")
        require(row["shared_output"] is not separate and row["positions"] == 37, "plan")
        require(row["payload_bytes"] == len(logical) and row["file_bytes"] == len(data), "size")
        require(len(row["tensors"]) == len(checks) and row["max_row_bytes"] == 256, "count")
        require(row["kv_bytes"] == 4736 and row["scratch_bytes"] == 7152, "bytes")
        require(row["work_bytes"] == 11888 and row["planned_bytes"] == 11888 + (1 << 20), "work")
        require(0 < row["metadata_peak_bytes"] <= 128 << 20, "metadata")
        require(row["crc32"] is None and all(t["crc32"] is None for t in row["tensors"]), "no CRC")
        for key in ("peak_payload_bytes", "live_payload_bytes", "scanned_bytes", "windows"):
            require(row[key] == 0, key)


def scan(exe, model):
    for separate in (False, True):
        data, logical, checks = fixture(separate)
        model.write_bytes(data)
        generic = ask(exe, ["--scan-weights", model])
        for cap in (256, 4097):
            args = [MODE, model, "--scan", "--positions", "37", "--work-bytes", "11888"]
            row = ask(exe, [*args, "--window-bytes", str(cap), "--weight-bytes", str(len(logical))])
            require(row["crc32"] == zlib.crc32(logical) == generic["crc32"], "CRC total")
            require([t["crc32"] for t in row["tensors"]] == checks, "CRC by tensor")
            require(row["scanned_bytes"] == generic["tensor_bytes"] == len(logical), "scan")
            require(0 < row["peak_payload_bytes"] <= cap and row["live_payload_bytes"] == 0, "window")
            require(row["generation"] is False and row["windows"] >= len(checks), "scope")
        require(model.read_bytes() == data, "mutated source")


def rejection(exe, model):
    data, logical, _ = fixture()
    model.write_bytes(data)
    base = [MODE, model, "--positions", "37"]
    for args in (
        base[:1],
        base[:2],
        base[:3],
        [*base, "--scan", "--scan"],
        [*base, "--scan", "1"],
        [*base, "--other", "1"],
        [*base, "--work-bytes"],
        [*base, "--positions", "37"],
    ):
        ask(exe, args, code=2, reason="invalid_arguments")
    for flag in ("--positions", "--work-bytes", "--weight-bytes", "--window-bytes"):
        for invalid in ("", "0", "01", "+1", "-1", " 1", "1 ", "1.0", "0x2", "x", str(1 << 64)):
            args = base[:2] if flag == "--positions" else base
            ask(exe, [*args, flag, invalid], code=2, reason="invalid_arguments")
        ask(exe, [*base, flag, "1", flag, "2"], code=2, reason="invalid_arguments")
    for flag, value, why in (
        ("--work-bytes", 11887, "budget_exhausted"),
        ("--window-bytes", 255, "window_too_small"),
        ("--weight-bytes", len(logical) - 1, "weight_limit"),
        ("--work-bytes", 1 << 31, "invalid_limits"),
        ("--weight-bytes", 1 << 41, "invalid_limits"),
        ("--window-bytes", 1 << 27, "invalid_limits"),
    ):
        ask(exe, [*base, flag, str(value), "--scan"], code=6, reason=why)
    ask(exe, [*base[:3], "38"], code=6, reason="context_exceeded")
    ask(exe, [MODE, model.with_suffix(".missing"), *base[2:]], code=6, reason="model_not_found")
    for body, reason in (
        (fixture(context=0)[0], "invalid_metadata"),
        (fixture(pre="qwen4")[0], "unsupported_tokenizer"),
        (data.replace(b"attn_q.bias", b"attn_p.bias"), "invalid_tensor"),
        (data[:40], "truncated_header"),
    ):
        model.write_bytes(body)
        ask(exe, [*base, "--scan"], code=6, reason=reason)
    model.write_bytes(data)
    require(ask(exe, base)["crc32"] is None, "recovery")


def isolation(exe, model):
    model.write_bytes(fixture()[0])
    bpe["isolation"](exe, model)
    ask(
        exe,
        [MODE, model.with_name("spm.gguf"), "--positions", "1"],
        code=6,
        reason="unsupported_architecture",
    )
    require(ask(exe, [MODE, model, "--positions", "1"])["generation"] is False, "no inference")
    require(ask(exe, ["--qwen2-render", model], b"258")["bytes_hex"] == b"abc".hex(), "BPE")


if __name__ == "__main__":
    binary = Path(sys.argv[1]).resolve(strict=True)
    group = sys.argv[2]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "HIDDEN веса.gguf"
        {"plan": plan, "scan": scan, "rejection": rejection, "isolation": isolation}[group](binary, path)
    print("S23", group, "PASS")
