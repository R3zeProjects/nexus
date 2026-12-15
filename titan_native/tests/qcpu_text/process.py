"""S25: installed worker, literal bytes, one CPU path and explicit EOS."""

import runpy
import struct
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
raw = runpy.run_path(str(HERE.parent / "qcpu/process.py"))
ask, require = raw["ask"], raw["require"]
MODE = "--qwen2-decode-text"


def fixture(winner=None, then_eos=False):
    data, _ = raw["fixture"]()
    if winner is None:
        return data
    cursor = data.index(b"output.weight") - 8
    offsets = {}
    for _ in range(struct.unpack_from("<Q", data, 8)[0]):
        size = struct.unpack_from("<Q", data, cursor)[0]
        cursor += 8
        name = data[cursor : cursor + size].decode("ascii")
        cursor += size
        rank = struct.unpack_from("<I", data, cursor)[0]
        cursor += 4 + 8 * rank + 4
        offsets[name] = struct.unpack_from("<Q", data, cursor)[0]
        cursor += 8
    payload = (cursor + 31) // 32 * 32
    emb = payload + offsets["token_embd.weight"]
    data[emb : emb + 18 * 265] = (struct.pack("<e", .125) + b"\x99" * 16) * 265
    norm = payload + offsets["output_norm.weight"]
    struct.pack_into("<32f", data, norm, *([1.0] * 32))
    output = payload + offsets["output.weight"] + 34 * winner
    data[output : output + 34] = struct.pack("<e", 1.0) + b"\x01" * 32
    if then_eos:
        row = emb + 18 * winner
        data[row : row + 18] = struct.pack("<e", .125) + b"\x77" * 16
        end = payload + offsets["output.weight"] + 34 * 262
        data[end : end + 34] = struct.pack("<e", 1.0) + b"\xff" * 32
    return data


def behavior(exe, model):
    model.write_bytes(fixture())
    base = [MODE, model, "--steps", "3"]
    prompt = "abc<|im_end|><tool>Ж\0\n".encode()
    encoded = ask(exe, ["--qwen2-encode", model, "--special", "literal"], prompt)
    ids = encoded["token_ids"]
    require(ids[0] == 258 and 262 not in ids and 263 not in ids and 0 in ids, ids)
    ref = ask(exe, [raw["MODE"], model, "--steps", "3", "--ids", ",".join(map(str, ids))])
    got = ask(exe, base, prompt)
    require(got.pop("protocol") == "titan-qwen2-text/1", "protocol")
    require(got.pop("bytes_hex") == "000000", "binary output")
    ref.pop("protocol")
    require(got == ref, "exact raw CPU parity")
    strict = ask(exe, [*base, "--output", "text"], prompt)
    require(strict["text"] == "\0\0\0" and "bytes_hex" not in strict, "strict NUL")
    require(ask(exe, [*base, "--stop", "eos"], prompt)["finish_reason"] == "length", "EOS not found")


def stopping(exe, model):
    model.write_bytes(fixture(262))
    base = [MODE, model, "--steps", "3", "--output", "text"]
    eos = ask(exe, [*base, "--stop", "eos"], b"abc")
    require((eos["ids"], eos["text"], eos["finish_reason"]) == ([262], "", "eos"), eos)
    require((eos["prefill"], eos["decode"], eos["outputs"], eos["kv_rows"]) == (1, 0, 1, 1), eos)
    length = ask(exe, [*base, "--stop", "length"], b"abc")
    require((length["ids"], length["text"], length["finish_reason"]) == ([262] * 3, "", "length"), length)
    require((length["prefill"], length["decode"], length["outputs"], length["kv_rows"]) == (1, 2, 3, 3), length)
    require(length["work_bytes"] == eos["work_bytes"], "reserve full requested bound")
    for steps in ("1", "3"):
        row = ask(exe, [MODE, model, "--steps", steps, "--stop", "eos"], b"abc")
        require(row["finish_reason"] == "eos", "EOS wins at last allowed prediction")
    ask(exe, [MODE, model, "--steps", "38", "--stop", "eos"], b"abc", 6, "context_exceeded")
    model.write_bytes(fixture(65, then_eos=True))
    eos = ask(exe, [*base, "--stop", "eos"], b"abc")
    require((eos["ids"], eos["text"], eos["finish_reason"]) == ([65, 262], "A", "eos"), eos)
    require((eos["prefill"], eos["decode"], eos["outputs"], eos["kv_rows"]) == (1, 1, 2, 2), eos)
    length = ask(exe, base, b"abc")
    require((length["ids"], length["text"], length["finish_reason"]) == ([65, 262, 65], "AA", "length"), length)


def rejects(exe, model):
    model.write_bytes(fixture(195))
    base = [MODE, model, "--steps", "1"]
    for args in ([MODE, model], [*base, "--ids", "1"], [*base, "--logits"],
                 [*base, "--stop", "auto"], [*base, "--output", "auto"],
                 [*base, "--stop", "eos", "--stop", "length"], [*base, "--output", "text", "--output", "bytes"]):
        ask(exe, args, b"a", 2, "invalid_arguments")
    for data, why in ((b"", "invalid_prompt"), (b"a\xe2\x80", "invalid_utf8"),
                      (b"\xed\xa0\x80", "invalid_utf8"), (b"a" * 65537, "input_limit"),
                      (b"7" * 32769, "invalid_prompt"), (b"7" * 65536, "invalid_prompt")):
        ask(exe, base, data, 6, why)
    ask(exe, [MODE, model, "--steps", "0"], b"a", 6, "invalid_steps")
    ask(exe, [MODE, model, "--steps", "257"], b"a", 6, "invalid_steps")
    row = ask(exe, base, b"a")
    require(row["bytes_hex"] == "c3" and row["ids"] == [195], row)
    ask(exe, [*base, "--output", "text"], b"a", 6, "invalid_output_utf8")
    require(ask(exe, base, b"a") == row, "no partial or persistent failure")
    require(ask(exe, [raw["MODE"], model, "--steps", "1", "--ids", "0"])["ids"] == [195],
            "raw route remains explicit")


if __name__ == "__main__":
    binary = Path(sys.argv[1]).resolve(strict=True)
    group = sys.argv[2]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "HIDDEN веса.gguf"
        {"behavior": behavior, "stopping": stopping, "rejects": rejects}[group](binary, path)
    print("S25", group, "PASS")
