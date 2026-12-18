"""Installed Qwen4Exp tokenizer; synthetic metadata and no model inference."""

import runpy
import struct
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
s22 = runpy.run_path(str(HERE / "qwen2/process.py"))
ask, require = s22["ask"], s22["require"]
ENC, DEC = "--qwen4-encode", "--qwen4-render"


def fixture(*, pre="qwen4", arch="qwen4exp", reset=265, eos=264, body=b"\xff" * 4):
    def pack(fmt, *data):
        return struct.pack("<" + fmt, *data)

    def text(value):
        data = value.encode()
        return pack("Q", len(data)) + data

    def value(key, kind, payload):
        return text(key) + pack("I", kind) + payload

    meta = value("general.architecture", 8, text(arch))
    for k, s in (("model", "gpt2"), ("pre", pre)):
        meta += value("tokenizer.ggml." + k, 8, text(s))
    for k, i in (("eos_token_id", eos), ("padding_token_id", 262)):
        meta += value("tokenizer.ggml." + k, 4, pack("I", i))
    meta += value("qwen4exp.ple.eos_token_id", 4, pack("I", reset))
    direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    extra = iter(range(256, 324))
    words = [chr(i if i in direct else next(extra)) for i in range(256)]
    words.extend(("ab", "abc", "xyz", "xyzz", "aaaa", "12"))
    words.extend(("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<t>", "<t>!", "[PAD]"))
    roles = [1] * 262 + [3] * 7 + [5]
    for k, kind, rows in (
        ("tokens", 8, [text(w) for w in words]),
        ("token_type", 5, [pack("i", v) for v in roles]),
        ("merges", 8, [text(p) for p in ("a b", "ab c", "xyz z")]),
    ):
        meta += value("tokenizer.ggml." + k, 9, pack("IQ", kind, len(rows)) + b"".join(rows))
    for key in ("add_bos_token", "add_eos_token", "clean_spaces"):
        meta += value("tokenizer.ggml." + key, 7, b"\0")
    prefix = b"GGUF" + pack("IQQ", 3, 1, 12) + meta + text("unused") + pack("IQIQ", 1, 1, 0, 0)
    return prefix + bytes(-len(prefix) % 32) + body


def result(**payload):
    return {"event": "result", "protocol": "titan-qwen4-tokenizer/1", "generation": False,
            "text_eos": 264, "padding_id": 262, **payload}


def encode(exe, model, data, *options):
    return ask(exe, [ENC, model, *options], data)


def render(exe, model, ids, *options):
    data = ",".join(map(str, ids)).encode()
    return ask(exe, [DEC, model, *options], data)


def behavior(exe, model):
    model.write_bytes(fixture())
    for data, ids in ((b"", []), (b"abc", [257]), (b"abcd", [257, 100]), (b"xyz", [258]),
                      (b"xyzz", [259]), (b"xyzzz", list(b"xyzzz")), (b"12", [49, 50]),
                      (b"\0", [0])):
        require(encode(exe, model, data) == result(special="literal", token_ids=ids), "known IDs")
        require(render(exe, model, ids) == result(show_special=False, bytes_hex=data.hex()), "known bytes")
    for data in ("café", "नमस्ते दुनिया", "বাংলা ভাষা", "  字🌧\r\n"):
        utf = data.encode()
        row = encode(exe, model, utf)
        require(render(exe, model, row["token_ids"])["bytes_hex"] == utf.hex(), "Unicode bytes")
    require(render(exe, model, [195, 0, 255])["bytes_hex"] == "c300ff", "binary pieces")


def markers(exe, model):
    model.write_bytes(fixture())
    text = b"a<|im_start|><think><!--x--></think><|im_end|><|endoftext|><t>!"
    plain = encode(exe, model, text)
    require(max(plain["token_ids"]) < 262, "caller markers literal")
    require(render(exe, model, plain["token_ids"])["bytes_hex"] == text.hex(), "literal bytes")
    ids = encode(exe, model, text, "--special", "all")["token_ids"]
    require([i for i in ids if i >= 262] == [263, 265, 266, 264, 262, 268], "explicit controls")
    require(render(exe, model, ids)["bytes_hex"] == b"a<!--x-->".hex(), "hide controls")
    require(render(exe, model, ids, "--show-special")["bytes_hex"] == text.hex(), "show controls")
    model.write_bytes(fixture(reset=262))
    require(encode(exe, model, text) == plain, "independent of PLE-reset setting")


def rejection(exe, model):
    model.write_bytes(fixture())
    args = [ENC, model]
    for flags in (["--special"], ["--special", "user"], ["--show-special"], ["--chat"]):
        ask(exe, [*args, *flags], b"x", 2, "invalid_arguments")
    for data in (b"\xed\xa0\x80", b"\xc3", b"\xff"):
        ask(exe, args, data, 6, "invalid_utf8")
    ask(exe, args, b"9" * 65537, 6, "input_limit")
    ask(exe, [DEC, model], b"0," * 65536 + b"0", 6, "input_limit")
    for data in (b"1,", b"-1", b"01", b"1,,2", b"269", b"4294967296", b"1\n\n"):
        ask(exe, [DEC, model], data, 6, "invalid_id")
    for bad in (fixture(pre="qwen35"), fixture(pre="qwen2"), fixture(arch="qwen2")):
        model.write_bytes(bad)
        ask(exe, args, b"x", 6, "unsupported_tokenizer")
    model.write_bytes(fixture(eos=262))
    ask(exe, args, b"x", 6, "invalid_controls")
    model.write_bytes(fixture()[:-1])
    ask(exe, args, b"x", 6, "truncated_gguf_weights")
    model.write_bytes(fixture())
    ask(exe, ["--qwen2-encode", model], b"x", 6, "unsupported_tokenizer")
    ask(exe, ["--qwen2-decode-text", model, "--steps", "1"], b"x", 6, "unsupported_tokenizer")
    ask(exe, ["--qwen2-decode-ids", model, "--steps", "1", "--ids", "1"], code=6,
        reason="unsupported_architecture")
    ask(exe, ["--qwen4-decode-ids", model, "--steps", "1", "--ids", "1"], code=2,
        reason="invalid_arguments")
    require(encode(exe, model, b"abc")["token_ids"] == [257], "recovery")
    model.write_bytes(s22["fixture"]())
    ask(exe, args, b"abc", 6, "unsupported_tokenizer")
    require(ask(exe, ["--qwen2-encode", model], b"abc")["token_ids"] == [258], "unchanged Qwen2 route")


if __name__ == "__main__":
    binary = Path(sys.argv[1]).resolve(strict=True)
    group = sys.argv[2]
    with tempfile.TemporaryDirectory() as work:
        model_path = Path(work) / "HIDDEN synthetic.gguf"
        {"behavior": behavior, "markers": markers, "rejection": rejection}[group](binary, model_path)
    print("Q4V", group, "PASS")
