"""Address arithmetic only. All synthetic payloads are deliberately interchangeable."""

import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

MODE = "--qwen4-ple-index"
MULTIPLIERS = (2**64 - 17, 211, 37)


def require(ok, label):
    if not ok:
        raise AssertionError(label)


def fixture(*, pre=b"qwen4", sizes=(13,) * 16):
    def raw(fmt, *data):
        return struct.pack("<" + fmt, *data)

    def label(s):
        return raw("Q", len(s)) + s

    def entry(key, code, payload):
        return label(key) + raw("I", code) + payload

    def array(key, seq):
        return entry(key, 9, raw("IQ", 10, len(seq)) + raw("Q" * len(seq), *seq))

    names = (b"a", b"b", b"<|endoftext|>", b"<|im_end|>", b"d")
    keys = [
        entry(b"general.architecture", 8, label(b"qwen4exp")),
        entry(b"tokenizer.ggml.model", 8, label(b"gpt2")),
        entry(b"tokenizer.ggml.pre", 8, label(pre)),
        entry(b"tokenizer.ggml.tokens", 9, raw("IQ", 8, len(names)) + b"".join(map(label, names))),
        entry(b"tokenizer.ggml.eos_token_id", 4, raw("I", 3)),
        entry(b"qwen4exp.block_count", 4, raw("I", 2)),
        entry(b"qwen4exp.attention.recurrent_layers", 9, raw("IQBB", 7, 2, 0, 1)),
        entry(b"qwen4exp.ple.layers", 9, raw("IQi", 5, 1, 1)),
        entry(b"qwen4exp.ple.ngram_size", 4, raw("I", 3)),
        entry(b"qwen4exp.ple.heads_per_ngram", 4, raw("I", 8)),
        entry(b"qwen4exp.embedding_length_per_layer_input", 4, raw("I", 128)),
        entry(b"qwen4exp.ple.eos_token_id", 4, raw("I", 2)),
        array(b"qwen4exp.ple.layer_multipliers", MULTIPLIERS),
        array(b"qwen4exp.ple.head_offsets", range(0, 208, 13)),
        array(b"qwen4exp.ple.head_vocab_sizes", sizes),
    ]
    table = label(b"per_layer_token_embd.weight") + raw("IQQIQ", 2, 128, 208, 7, 0)
    prefix = b"GGUF" + raw("IQQ", 3, 1, len(keys)) + b"".join(keys) + table
    return prefix + bytes(-len(prefix) % 32), 208 * 96


def invoke(exe, model, args, code=0, reason=None):
    p = subprocess.run([exe, MODE, model, *args], input=b"", capture_output=True, timeout=20, check=False)
    require(p.returncode == code and not p.stderr, "exit status")
    require(p.stdout.endswith(b"\n") and p.stdout.count(b"\n") == 1 and b"PRIVATE" not in p.stdout, "frame")
    frame = json.loads(p.stdout)
    if code:
        require(frame == {"event": "fatal" if code == 2 else "error", "reason": reason}, "rejection")
    return frame


def oracle(tokens):
    rows = []
    for i, current in enumerate(tokens):
        seq = [current]
        for j in (i - 1, i - 2):
            seq.append(2 if j < 0 or (len(seq) == 2 and seq[1] == 2) else tokens[j])
        heads = []
        for h in range(16):
            value = 0
            for token, mult in zip(seq[: 2 + h // 8], MULTIPLIERS):
                value ^= token * mult
            heads.append(13 * h + (value % (1 << 64)) % 13)
        rows.append(heads)
    return rows


def csv(ids):
    return ",".join(map(str, ids))


def behavior(exe, model):
    prefix, size = fixture()
    model.write_bytes(prefix + bytes(size))
    tokens = [1, 4, 3, 2, 0, 2, 2, 1] * 32
    expected = {
        "event": "result",
        "protocol": "titan-qwen4-ple/1",
        "backend": "none",
        "generation": False,
        "source": "file",
        "heads": 16,
        "positions": 256,
        "rows": oracle(tokens),
    }
    args = ["--ids", csv(tokens)]
    require(invoke(exe, model, args) == expected, "independent address oracle")
    model.write_bytes(prefix + b"\xff" * size)
    require(invoke(exe, model, args) == expected, "no tensor dependency")
    for start in (1, 2, 3, 4, 7, 129, 255):
        tail = invoke(
            exe, model, ["--ids", csv(tokens[start:]), "--history", csv(tokens[max(0, start - 2) : start])]
        )
        require(tail["rows"] == expected["rows"][start:], "partition continuity")


def header(exe, model):
    prefix, size = fixture()
    total = len(prefix) + size
    args = ["--prefix-file-bytes", str(total), "--ids", "1,4,0"]
    model.write_bytes(prefix)
    answer = invoke(exe, model, args)
    require(answer["source"] == "prefix" and answer["rows"] == oracle([1, 4, 0]), "prefix only")
    invoke(exe, model, args[2:], 6, "truncated_gguf_weights")
    invoke(exe, model, [args[0], str(total + 32), *args[2:]], 6, "invalid_prefix_extent")
    invoke(exe, model, [args[0], str(total - 1), *args[2:]], 6, "truncated_gguf_weights")
    for data in (prefix[:-1], prefix + b"x", prefix + bytes(size)):
        model.write_bytes(data)
        invoke(exe, model, args, 6, "invalid_prefix_extent")


def reject(exe, model):
    for changes, reason in (
        ({"pre": b"qwen2"}, "unsupported_ple_profile"),
        ({"sizes": (13,) * 15}, "invalid_ple_metadata"),
        ({"sizes": (13,) * 15 + (14,)}, "invalid_ple_range"),
    ):
        prefix, size = fixture(**changes)
        model.write_bytes(prefix + bytes(size))
        invoke(exe, model, ["--ids", "1"], 6, reason)
    prefix, size = fixture()
    model.write_bytes(prefix + bytes(size))
    base = ["--ids", "1"]
    for args in (
        [],
        ["--ids"],
        [*base, *base],
        [*base, "--other", "1"],
        [*base, "--history", "0,1,2"],
        [*base, "--prefix-file-bytes", "0"],
        [*base, "--prefix-file-bytes", "-1"],
        [*base, "--history", "1", "--history", "2"],
        ["--ids", csv([0] * 257)],
    ):
        invoke(exe, model, args, 2, "invalid_arguments")
    for ids in ("", "1,", ",0", "00", "1,-1", " 2", "4294967296", "0,+1"):
        invoke(exe, model, ["--ids", ids], 2, "invalid_arguments")
    for args in (["--ids", "1,5"], [*base, "--history", "5,2"]):
        invoke(exe, model, args, 6, "invalid_id")
    require(invoke(exe, model, base)["rows"] == oracle([1]), "recovery")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(sys.argv[1]).resolve(strict=True)
        group = sys.argv[2]
        {"behavior": behavior, "header": header, "reject": reject}[group](
            binary, Path(tmp) / "PRIVATE модель.gguf"
        )
    print("PLE", group, "PASS")
