"""S3 · Black-box CPU ID decoding. Fixture values are generated without external dependencies."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def require(test, message):
    if not test:
        raise AssertionError(message)


def fixture(*, tied=False, wrong_shape=False, groups=1, k=2, v=2):
    def pack(fmt, *args):
        return struct.pack("<" + fmt, *args)

    def string(value):
        b = value.encode()
        return pack("Q", len(b)) + b

    def integer(key, value):
        return string("llama." + key) + pack("II", 4, value)

    meta = string("general.architecture") + pack("I", 8) + string("llama")
    for key, n in (
        ("context_length", 8),
        ("embedding_length", 4),
        ("block_count", 1),
        ("attention.head_count", 2),
        ("attention.head_count_kv", groups),
        ("rope.dimension_count", 2),
        ("feed_forward_length", 8),
    ):
        if n is not None:
            meta += integer(key, n)
    meta += string("llama.attention.layer_norm_rms_epsilon") + pack("If", 6, 1.0e-5)
    meta += string("tokenizer.ggml.tokens") + pack("IIQ", 9, 8, 5) + b"".join(string(c) for c in "abcde")
    tensors = [
        ("token_embd", 4, 5),
        ("output_norm", 4, 1),
        ("output", 4, 5),
        ("blk.0.attn_norm", 4, 1),
        ("blk.0.attn_q", 4, 4),
        ("blk.0.attn_k", 4, 3 if wrong_shape else k),
        ("blk.0.attn_v", 4, v),
        ("blk.0.attn_output", 4, 4),
        ("blk.0.ffn_norm", 4, 1),
        ("blk.0.ffn_gate", 4, 8),
        ("blk.0.ffn_up", 4, 8),
        ("blk.0.ffn_down", 8, 4),
    ]
    index = b"GGUF" + pack("IQQ", 3, len(tensors), 9 if groups is None else 10) + meta
    data = b""
    for i, (name, x, y) in enumerate(tensors):
        data += b"\0" * (-len(data) % 32)
        shape = pack("IQ", 1, x) if y == 1 else pack("IQQ", 2, x, y)
        index += string(name + ".weight") + shape + pack("IQ", 0, len(data))
        for j in range(x * y):
            value = 1 if y == 1 else ((j * 7 + i * 3) % 13 - 6) / 8
            if tied and i == 2:
                value = 0
            data += pack("f", value)
    return index + b"\0" * (-len(index) % 32) + data


def ask(exe, flags, code=0):
    proc = subprocess.run([exe, *flags], input=b"", capture_output=True, timeout=15, check=False)
    require(proc.returncode == code and not proc.stderr, (proc.returncode, code))
    require(proc.stdout.endswith(b"\n") and proc.stdout.count(b"\n") == 1, "frame")
    require(b".gguf" not in proc.stdout and b"HIDDEN" not in proc.stdout, "filename")
    row = json.loads(proc.stdout)
    if code:
        require(set(row) == {"event", "reason"}, "partial reply")
    return row


def flags(path, ids="1,4", steps="3"):
    return ["--decode-ids", path, "--ids", ids, "--steps", steps]


def content(exe, path):
    row = ask(exe, flags(path))
    require(
        row
        == {
            "event": "decoded",
            "protocol": "titan-ids/1",
            "scope": "token_ids_only",
            "backend": "cpu",
            "generation": True,
            "input_tokens": 2,
            "steps": 3,
            "vocab": 5,
            "ids": [0, 3, 0],
            "kv_bytes": 64,
            "workspace_bound_bytes": 1544,
            "peak_payload_bytes": 128,
            "live_payload_bytes": 0,
        },
        row,
    )
    require(ask(exe, flags(path, "0,2,3", "4"))["ids"] == [0, 3, 0, 3], "history")
    require(ask(exe, flags(path, "4,4", "6"))["ids"] == [4] * 6, "limit")
    path.write_bytes(fixture(tied=True))
    require(ask(exe, flags(path, "2,2", "3"))["ids"] == [0, 0, 0], "EOS or tie")


def mha(exe, path):
    """S17.P01: missing KV count means full MHA, never guessed GQA."""
    path.write_bytes(fixture(groups=2, k=4, v=4))
    explicit = ask(exe, flags(path))
    require(explicit["kv_bytes"] == 128, explicit)
    implicit = fixture(groups=None, k=4, v=4)
    path.write_bytes(implicit)
    require(ask(exe, flags(path)) == explicit, "MHA default")
    name = b"llama.attention.head_count_kv"
    bad_type = fixture(groups=2, k=4, v=4).replace(name + b"\x04", name + b"\x05", 1)
    for blob, reason in (
        (fixture(groups=None, k=2, v=2), "invalid_tensor"),
        (fixture(groups=None, k=4, v=2), "invalid_tensor"),
        (fixture(groups=None, k=2, v=4), "invalid_tensor"),
        (fixture(groups=0, k=4, v=4), "invalid_metadata"),
        (fixture(groups=3, k=4, v=4), "invalid_metadata"),
        (bad_type, "invalid_metadata"),
    ):
        path.write_bytes(blob)
        require(ask(exe, flags(path), 6) == {"event": "error", "reason": reason}, reason)
    path.write_bytes(implicit)
    require(ask(exe, flags(path)) == explicit, "post-error")
    path.write_bytes(fixture())
    content(exe, path)


def arguments(exe, path):
    for item in (
        "",
        "01",
        "00",
        "+1",
        "-1",
        "1 ",
        " 1",
        "1.0",
        "1,,2",
        ",1",
        "1,",
        "0x1",
        "я",
        str(2**32),
        "5" * 999,
        "1," * 4096 + "0",
    ):
        require(ask(exe, flags(path, item), 2)["reason"] == "invalid_arguments", "ids")
    for value in ("", "0", "01", "+1", "1 ", "-1", "1,2", "257", str(2**32)):
        require(ask(exe, flags(path, "0", value), 2)["reason"] == "invalid_arguments", "steps")
    for args in (
        flags(path)[:-1],
        flags(path) + ["extra"],
        ["--decode-ids", path, "--ids", "0", "--device", "gpu"],
    ):
        require(ask(exe, args, 2)["reason"] == "invalid_arguments", "syntax")
    content(exe, path)


def errors(exe, path):
    path.unlink()
    require(ask(exe, flags(path), 6)["reason"] == "model_not_found", "not found")
    for raw, reason in (
        (b"x", "truncated_header"),
        (fixture()[:-1], "truncated_gguf_weights"),
        (fixture(wrong_shape=True), "invalid_tensor"),
    ):
        path.write_bytes(raw)
        require(ask(exe, flags(path), 6) == {"event": "error", "reason": reason}, reason)
    path.write_bytes(fixture())
    for item, steps, reason in (
        ("5", "1", "invalid_id"),
        (str(2**32 - 1), "1", "invalid_id"),
        ("1,1", "7", "context_exceeded"),
    ):
        require(ask(exe, flags(path, item, steps), 6)["reason"] == reason, reason)
    content(exe, path)


def pipe(exe, path):
    reader, writer = os.pipe()
    os.close(reader)
    try:
        p = subprocess.run(
            [exe, *flags(path)], input=b"", stdout=writer, stderr=subprocess.PIPE, timeout=10, check=False
        )
        require(p.returncode == 4 and not p.stderr, "closed output")
    finally:
        os.close(writer)
    for op in ("--model", "--generate"):
        require(ask(exe, [op, path], 3)["reason"] == "not_implemented", "no fallback")
    content(exe, path)


if __name__ == "__main__":
    binary = Path(sys.argv[1]).resolve(strict=True)
    group = sys.argv[2]
    with tempfile.TemporaryDirectory() as work:
        model = Path(work) / "HIDDEN проверка декодера.gguf"
        model.write_bytes(fixture())
        {"content": content, "arguments": arguments, "errors": errors, "pipe": pipe, "mha": mha}[group](
            binary, model
        )
    print("S3", group, "PASS")
