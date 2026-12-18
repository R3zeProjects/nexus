"""S22 installed CLI: exact bytes, no fallback and no Qwen generation."""

from __future__ import annotations

import json
import runpy
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def fixture(*, pre="qwen2", invalid=False):
    def pack(fmt, *args):
        return struct.pack("<" + fmt, *args)

    def string(text):
        b = text.encode()
        return pack("Q", len(b)) + b

    def value(name, kind, body):
        return string(name) + pack("I", kind) + body

    meta = value("general.architecture", 8, string("qwen2"))
    for key, label in (("pre", pre), ("model", "gpt2")):
        meta += value("tokenizer.ggml." + key, 8, string(label))
    for key, n in (("bos_token_id", 260), ("eos_token_id", 262), ("padding_token_id", 260)):
        meta += value("tokenizer.ggml." + key, 4, pack("I", n))
    direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    extra = iter(range(256, 324))
    words = [chr(i if i in direct else next(extra)) for i in range(256)]
    words.extend(("bc", "ab", "abc", "12", "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<tool>", "[PAD]"))
    types = [1] * 260 + [3, 3, 3, 4, 5]
    pairs = ["b c", "a b", "a bc", "b c" if invalid else "1 2"]
    for key, kind, rows in (
        ("tokens", 8, [string(w) for w in words]),
        ("token_type", 5, [pack("i", i) for i in types]),
        ("merges", 8, [string(p) for p in pairs]),
    ):
        meta += value("tokenizer.ggml." + key, 9, pack("IQ", kind, len(rows)) + b"".join(rows))
    meta += value("tokenizer.ggml.add_bos_token", 7, b"\0")
    meta += value("tokenizer.chat_template", 8, string("HIDDEN {{ unused }}"))
    header = b"GGUF" + pack("IQQ", 3, 1, 11) + meta + string("w") + pack("IQIQ", 1, 1, 0, 0)
    return header + bytes(-len(header) % 32) + bytes(4)


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def ask(exe, args, data=b"", code=0, reason=None):
    p = subprocess.run([exe, *args], input=data, capture_output=True, timeout=20, check=False)
    require(p.returncode == code and not p.stderr, (p.returncode, code, p.stdout[:120]))
    require(p.stdout.count(b"\n") == 1 and p.stdout.endswith(b"\n"), "one frame")
    require(b"HIDDEN" not in p.stdout and b".gguf" not in p.stdout, "no internal data")
    row = json.loads(p.stdout)
    if code:
        event = "fatal" if code == 2 else "error"
        require(row == {"event": event, "reason": reason}, (row, reason))
    return row


def result(**payload):
    return {"event": "result", "protocol": "titan-qwen2-tokenizer/1", "generation": False, **payload}


def behavior(exe, model):
    enc, dec = ["--qwen2-encode", model], ["--qwen2-render", model]
    require(ask(exe, enc) == result(special="user", token_ids=[]), "empty encode")
    require(ask(exe, dec, b"\n") == result(show_special=False, bytes_hex=""), "empty render")
    a, b = b"<tool>", b"<|im_end|>"
    tail = "Ж🙂\0\r\n".encode()
    original = b"abc12" + a + b + tail
    for policy, seq in (("literal", [*a, *b]), ("user", [263, *b]), ("all", [263, 262])):
        ids = [258, 49, 50, *seq, *tail]
        expected = result(special=policy, token_ids=ids)
        require(ask(exe, [*enc, "--special", policy], original) == expected, policy)
        if policy == "user":
            require(ask(exe, enc, original) == expected, "default")
        payload = ",".join(map(str, ids)).encode()
        row = ask(exe, [*dec, "--show-special"], payload)
        require(row == result(show_special=True, bytes_hex=original.hex()), "lossless")
        raw = original.replace(b, b"") if policy == "all" else original
        require(ask(exe, dec, payload + b"\n") == result(show_special=False, bytes_hex=raw.hex()), "hidden")
    require(ask(exe, dec, b"195,0,255") == result(show_special=False, bytes_hex="c300ff"), "binary")
    require(ask(exe, enc, b"7" * 65536)["token_ids"] == [55] * 65536, "exact byte limit")
    require(ask(exe, dec, b"0," * 65535 + b"0\n")["bytes_hex"] == "00" * 65536, "exact ID limit")


def rejection(exe, model):
    enc, dec = ["--qwen2-encode", model], ["--qwen2-render", model]
    for args in (
        enc[:1],
        dec[:1],
        [*enc, "--special"],
        [*enc, "--special", "on"],
        [*dec, "--special", "all"],
        [*enc, "--show-special"],
        [*dec, "--show-special", "1"],
        [*dec, "--other"],
    ):
        ask(exe, args, code=2, reason="invalid_arguments")
    for data in (
        b"1,",
        b",0",
        b"00",
        b"-0",
        b"+1",
        b" 1",
        b"1 ",
        b"1\n\n",
        b"0,,3",
        b"\r\n",
        b"0\0",
        b"4294967296",
        b"4294967295",
        b"0,264",
        b"258,265",
    ):
        ask(exe, dec, data, 6, "invalid_id")
    for data in (b"\xff", b"abc\xe2\x80", b"\xc0\x80", b"\xed\xa0\x80", b"\xf4\x90\x80\x80"):
        ask(exe, enc, data, 6, "invalid_utf8")
    ask(exe, enc, b"1" * 65537, 6, "input_limit")
    ask(exe, dec, b"0," * 65536 + b"0", 6, "input_limit")
    ask(exe, dec, b"0" * (65536 * 11 + 1), 6, "input_limit")
    ask(exe, [enc[0], model.with_suffix(".missing")], code=6, reason="model_not_found")
    for data, reason in (
        (fixture(pre="qwen4"), "unsupported_tokenizer"),
        (fixture(invalid=True), "invalid_merges"),
        (fixture()[:32], "truncated_header"),
        (b"NOPE" + bytes(48), "bad_magic"),
    ):
        model.write_bytes(data)
        ask(exe, enc, b"abc", 6, reason)
    model.write_bytes(fixture())
    require(ask(exe, enc, b"abc")["token_ids"] == [258], "good after error")


def isolation(exe, model):
    spm = runpy.run_path(str(Path(__file__).resolve().parents[1] / "completion/process.py"))
    plain = model.with_name("spm.gguf")
    plain.write_bytes(spm["fixture"]())
    require(spm["ask"](exe, plain)["output"] == "AAA", "before")
    ask(exe, ["--qwen2-encode", plain], b"abc", 6, "unsupported_tokenizer")
    ask(exe, ["--complete", model, "--steps", "1"], b"abc", 6, "unsupported_tokenizer")
    require(
        ask(exe, ["--qwen2-encode", model], b"abc") == result(special="user", token_ids=[258]), "only BPE"
    )
    require(spm["ask"](exe, plain)["output"] == "AAA", "after")


if __name__ == "__main__":
    binary = Path(sys.argv[1]).resolve(strict=True)
    group = sys.argv[2]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "HIDDEN слова.gguf"
        path.write_bytes(fixture())
        {"behavior": behavior, "rejection": rejection, "isolation": isolation}[group](binary, path)
    print("S22", group, "PASS")
