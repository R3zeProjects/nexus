"""S4 text black box: small procedural vocabulary with a controllable output and explicit EOS."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def require(condition, why):
    if not condition:
        raise AssertionError(why)


def fixture(winner=260, *, stop_after_one=False, kind="llama"):
    def pack(fmt, *args):
        return struct.pack("<" + fmt, *args)

    def string(text):
        b = text.encode()
        return pack("Q", len(b)) + b

    def number(key, value):
        return string(key) + pack("II", 4, value)

    def table(key, kind, rows):
        return string("tokenizer.ggml." + key) + pack("IIQ", 9, kind, len(rows)) + b"".join(rows)

    meta = string("general.architecture") + pack("I", 8) + string("llama")
    for key, n in (
        ("context_length", 8),
        ("embedding_length", 2),
        ("block_count", 1),
        ("attention.head_count", 1),
        ("attention.head_count_kv", 1),
        ("rope.dimension_count", 2),
        ("feed_forward_length", 2),
    ):
        meta += number("llama." + key, n)
    meta += string("llama.attention.layer_norm_rms_epsilon") + pack("If", 6, 1e-5)
    meta += string("tokenizer.ggml.model") + pack("I", 8) + string(kind)
    for idx, key in enumerate(("unknown", "bos", "eos")):
        meta += number("tokenizer.ggml." + key + "_token_id", idx)
    pieces = ["<unk>", "<s>", "</s>", *(f"<0x{v:02X}>" for v in range(256)), "▁", "A"]
    meta += table("tokens", 8, [string(s) for s in pieces])
    meta += table("scores", 6, [pack("f", 0.0)] * len(pieces))
    meta += table("token_type", 5, [pack("i", v) for v in [2, 3, 3] + [6] * 256 + [1, 1]])
    index = b"GGUF" + pack("IQQ", 3, 12, 16) + meta
    data = b""

    def add(key, values, vector=False):
        nonlocal data, index
        data += b"\0" * (-len(data) % 32)
        shape = pack("IQ", 1, 2) if vector else pack("IQQ", 2, 2, len(values) // 2)
        index += string(key + ".weight") + shape + pack("IQ", 0, len(data))
        data += pack(f"{len(values)}f", *values)

    embedding = [1.0, 0.0] * len(pieces)
    output = [0.0, 0.0] * len(pieces)
    output[2 * winner] = 1.0
    if stop_after_one:
        embedding[2 * winner : 2 * winner + 2] = [0.0, 1.0]
        output[5] = 1.0
        # A decoded EOS would incorrectly touch this value.
        embedding[4] = float("nan")
    add("token_embd", embedding)
    add("output", output)
    add("output_norm", [1.0, 1.0], True)
    for layer in ("attn_norm", "ffn_norm"):
        add("blk.0." + layer, [1.0, 1.0], True)
    for layer in ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"):
        add("blk.0." + layer, [0.0] * 4)
    return index + b"\0" * (-len(index) % 32) + data


def ask(exe, path, prompt=b"X", steps="3", code=0, *, args=None):
    flags = ["--complete", path, "--steps", steps] if args is None else args
    result = subprocess.run([exe, *flags], input=prompt, capture_output=True, timeout=15, check=False)
    require(result.returncode == code and not result.stderr, (result.returncode, code, result.stdout[:120]))
    require(result.stdout.count(b"\n") == 1 and result.stdout.endswith(b"\n"), "one frame")
    require(b"HIDDEN" not in result.stdout and b".gguf" not in result.stdout, "redaction")
    row = json.loads(result.stdout)
    if code:
        require(set(row) == {"event", "reason"}, "no partial result")
    return row


def content(exe, path):
    r = ask(exe, path)
    require(
        r
        == {
            "event": "result",
            "protocol": "titan-plain/1",
            "scope": "plain_text_only",
            "backend": "cpu",
            "generation": True,
            "input_tokens": 3,
            "generated_tokens": 3,
            "token_ids": [260] * 3,
            "output": "AAA",
            "finish_reason": "length",
            "kv_bytes": 80,
            "workspace_bound_bytes": 4 * (32 + 12 + 522 + 256) + 40,
            "peak_payload_bytes": 261 * 2 * 4,
            "live_payload_bytes": 0,
        },
        r,
    )
    for v in (0, 9, 10, 13, 27, 34, 92, 127):
        path.write_bytes(fixture(3 + v))
        row = ask(exe, path)
        require(row["output"] == chr(v) * 3 and row["token_ids"] == [3 + v] * 3, v)
    path.write_bytes(fixture(259))
    require(ask(exe, path)["output"] == "   ", "no strip")
    path.write_bytes(fixture(2))
    stop = ask(exe, path)
    require(
        stop["finish_reason"] == "stop" and stop["output"] == "" and not stop["token_ids"], "immediate EOS"
    )
    low = ask(exe, path, args=["--decode-ids", path, "--ids", "3", "--steps", "3"])
    require(low["ids"] == [2, 2, 2], "unchanged S3")
    path.write_bytes(fixture(stop_after_one=True))
    row = ask(exe, path)
    require(
        row["finish_reason"] == "stop" and row["token_ids"] == [260] and row["output"] == "A", "EOS after A"
    )


def arguments(exe, path):
    for prompt, reason in (
        (b"", "invalid_prompt"),
        (b"a\0HIDDEN", "invalid_prompt"),
        (b"\xff", "invalid_utf8"),
        (b"\xed\xa0\x80", "invalid_utf8"),
        (b"X" * 65537, "input_limit"),
        (b"X" * 65536, "context_exceeded"),
        (b"XXXX", "context_exceeded"),
    ):
        require(ask(exe, path, prompt, code=6)["reason"] == reason, reason)
    for invalid in ("", "0", "00", "01", "-1", "+1", "2 ", "1.1", "257", str(2**64)):
        require(ask(exe, path, steps=invalid, code=2)["reason"] == "invalid_arguments", "step syntax")
    for args in (
        ["--complete"],
        ["--complete", path, "--steps"],
        ["--complete", path, "--steps", "2", "extra"],
        ["--complete", path, "--prompt", "X"],
        ["--complete", path, "--chat", "1"],
    ):
        require(ask(exe, path, code=2, args=args)["reason"] == "invalid_arguments", "syntax")
    require(ask(exe, path, b"X\r\n")["input_tokens"] == 5, "retained CRLF; exact fit")
    require(ask(exe, path, b" X ")["input_tokens"] == 5, "spaces")
    require(ask(exe, path, b"<s>")["input_tokens"] == 2, "explicit BOS")
    require(ask(exe, path, b"</s>")["output"] == "AAA", "input EOS is not stop")
    require(ask(exe, path, b"X", "5")["generated_tokens"] == 5, "exact fit")


def errors(exe, path):
    path.unlink()
    require(ask(exe, path, code=6)["reason"] == "model_not_found", "missing")
    for data, reason in (
        (fixture()[:-1], "truncated_gguf_weights"),
        (fixture(kind="bpe"), "unsupported_tokenizer"),
        (fixture(3 + 255), "invalid_output_utf8"),
        (fixture(3 + 0xE0), "invalid_output_utf8"),
    ):
        path.write_bytes(data)
        require(ask(exe, path, code=6)["reason"] == reason, reason)
    path.write_bytes(fixture())
    require(ask(exe, path)["output"] == "AAA", "next request")


def pipe(exe, path):
    read, write = os.pipe()
    os.close(read)
    try:
        p = subprocess.run(
            [exe, "--complete", path, "--steps", "2"],
            input=b"X",
            stdout=write,
            stderr=subprocess.PIPE,
            check=False,
            timeout=15,
        )
        require(p.returncode == 4 and not p.stderr, "closed output")
    finally:
        os.close(write)
    require(ask(exe, path, args=["--capabilities"])["scope"] == "control_only", "control unchanged")
    require(ask(exe, path, code=3, args=["--generate", path])["reason"] == "not_implemented", "no alias")
    require(ask(exe, path)["output"] == "AAA", "next process")


def library(exe, path):
    p = subprocess.run([exe, path], input=b"", capture_output=True, timeout=20, check=False)
    require(p.returncode == 0 and not p.stderr and b"S4 C01" in p.stdout, (p.returncode, p.stderr[:180]))
    print(p.stdout.decode().strip())


if __name__ == "__main__":
    binary = Path(sys.argv[1]).resolve(strict=True)
    group = sys.argv[2]
    with tempfile.TemporaryDirectory() as tmp:
        model = Path(tmp) / "HIDDEN слова.gguf"
        model.write_bytes(fixture())
        {"content": content, "arguments": arguments, "errors": errors, "pipe": pipe, "library": library}[
            group
        ](binary, model)
    print("S4", group, "PASS")
