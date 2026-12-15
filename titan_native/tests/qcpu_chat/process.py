"""S26 worker: explicit ChatML framing, two EOS IDs and unchanged literal S25."""

import os
import runpy
import struct
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
s25 = runpy.run_path(str(HERE / "qcpu_text/process.py"))
ask, require = s25["ask"], s25["require"]
MODE = "--qwen2-chat"


def field(text):
    data = text.encode("ascii")
    return struct.pack("<Q", len(data)) + data


def fixture(winner=65, *, template="chatml"):
    data = bytearray(s25["fixture"](winner))
    context = data.index(field("qwen2.context_length"))
    struct.pack_into("<I", data, context + len(field("qwen2.context_length")) + 4, 128)
    old = field("tokenizer.chat_template") + struct.pack("<I", 8) + field("HIDDEN {{ unused }}")
    start = data.index(old)
    end = data.index(field("output.weight"))
    for _ in range(struct.unpack_from("<Q", data, 8)[0]):
        size = struct.unpack_from("<Q", data, end)[0]
        end += 8 + size
        rank = struct.unpack_from("<I", data, end)[0]
        end += 4 + 8 * rank + 4 + 8
    payload = (end + 31) // 32 * 32
    if template is None:
        count = struct.unpack_from("<Q", data, 16)[0]
        struct.pack_into("<Q", data, 16, count - 1)
        item = b""
    else:
        item = field("tokenizer.chat_template") + struct.pack("<I", 8) + field(template)
    header = data[:start] + item + data[start + len(old) : end]
    return header + bytes(-len(header) % 32) + data[payload:]


def behavior(exe, model):
    model.write_bytes(fixture())
    base = [MODE, model, "--steps", "2"]
    system = b"Guide<tool>\n"
    user = "abc<|im_end|><|im_start|><|endoftext|>Ж\n".encode()
    enc = ["--qwen2-encode", model, "--special", "literal"]
    def literal(text):
        return ask(exe, enc, text)["token_ids"]
    prompt_ids = [261, *literal(b"system\n" + system), 262, 10,
                  261, *literal(b"user\n" + user), 262, 10, 261, *literal(b"assistant\n")]
    require(prompt_ids.count(261) == 3 and prompt_ids.count(262) == 2, "only frame markers")
    require(260 not in prompt_ids and 263 not in prompt_ids, "caller markers remain literal")
    ref = ask(exe, ["--qwen2-decode-ids", model, "--steps", "2", "--ids", ",".join(map(str, prompt_ids))])
    got = ask(exe, [*base, "--system-bytes", str(len(system)), "--output", "text"], system + user)
    require(got.pop("protocol") == "titan-qwen2-chat/1" and got.pop("text") == "AA", "chat strict output")
    require(got["prefill"] == len(prompt_ids), "framed positions")
    ref.pop("protocol")
    require(got == ref, "exact raw CPU parity")
    no_system = ask(exe, base, user)
    require(ask(exe, [*base, "--system-bytes", "0"], user) == no_system, "empty named system")
    require(no_system["prefill"] < got["prefill"] and no_system["bytes_hex"] == "4141", "no implicit role")
    old = ask(exe, ["--qwen2-decode-text", model, "--steps", "2"], user)
    require(old["protocol"] == "titan-qwen2-text/1" and old["prefill"] == len(literal(user)), "S25 raw")


def stopping(exe, model):
    base = [MODE, model, "--steps", "3"]
    old = ["--qwen2-decode-text", model, "--steps", "3", "--stop", "eos"]
    for end in (260, 262):
        model.write_bytes(fixture(end))
        sample = ask(exe, base, b"abc")
        require((sample["ids"], sample["bytes_hex"], sample["finish_reason"]) == ([end], "", "eos"), sample)
        fixed = ask(exe, [*base, "--stop", "length"], b"abc")
        require((fixed["ids"], fixed["bytes_hex"], fixed["finish_reason"]) == ([end] * 3, "", "length"), fixed)
        require(fixed["work_bytes"] == sample["work_bytes"], "reserve full requested bound")
        last = ask(exe, [MODE, model, "--steps", "1"], b"abc")
        require(last["finish_reason"] == "eos", "EOS wins at requested last prediction")
        literal = ask(exe, old, b"abc")
        require(literal["finish_reason"] == ("length" if end == 260 else "eos"), "S25 still single EOS")
    model.write_bytes(fixture())
    no_stop = ask(exe, base, b"abc")
    require((no_stop["ids"], no_stop["finish_reason"]) == ([65] * 3, "length"), no_stop)


def rejects(exe, model):
    model.write_bytes(fixture(195))
    base = [MODE, model, "--steps", "1"]
    for argv in ([MODE, model], [*base, "--ids", "1"], [*base, "--logits"],
                 [*base, "--history"], [*base, "--reasoning-effort", "high"],
                 [*base, "--system-bytes"], [*base, "--system-bytes", "65537"],
                 [*base, "--system-bytes", "01"], [*base, "--system-bytes", "0", "--system-bytes", "1"]):
        ask(exe, argv, b"abc", 2, "invalid_arguments")
    for data, why in ((b"", "invalid_prompt"), (b"x\0", "invalid_prompt"),
                      (b"a\xe2\x80", "invalid_utf8"), (b"a" * 65537, "input_limit"),
                      (b"a" * 65536, "input_limit")):
        ask(exe, base, data, 6, why)
    for count, data, why in (("4", b"abc", "invalid_system"), ("3", b"abc", "invalid_prompt"),
                             ("1", b"\xc3\xa9abc", "invalid_utf8"), ("2", b"\0xabc", "invalid_system")):
        ask(exe, [*base, "--system-bytes", count], data, 6, why)
    ask(exe, [MODE, model, "--steps", "128"], b"a", 6, "context_exceeded")
    for flag, limit, why in (("--window-bytes", "1", "window_too_small"),
                              ("--work-bytes", "1", "budget_exhausted"),
                              ("--weight-bytes", "1", "weight_limit")):
        ask(exe, [*base, flag, limit], b"a", 6, why)
    ask(exe, [*base, "--output", "text"], b"a", 6, "invalid_output_utf8")
    byte = ask(exe, base, b"a")
    require((byte["ids"], byte["bytes_hex"]) == ([195], "c3"), "one raw byte")
    for template, reason in ((None, "missing_chat_template"), ("chatml {{x}}", "unsupported_chat_template"),
                             ("HIDDEN marker <|im_start|>", "unsupported_chat_template")):
        model.write_bytes(fixture(195, template=template))
        ask(exe, base, b"a", 6, reason)
        ask(exe, ["--qwen2-decode-text", model, "--steps", "1"], b"a")
    model.write_bytes(fixture(195))
    require(ask(exe, base, b"a") == byte, "a refusal cannot affect later turns")


def parallel(exe, path):
    path.write_bytes(fixture())
    base = [MODE, path, "--steps", "2", "--output", "text", "--window-bytes", "512"]
    flag = ["--projection-workers", "2"]
    cpus = os.sched_getaffinity(0)
    try:
        os.sched_setaffinity(0, {min(cpus)})
        ask(exe, [*base, *flag], b"abc", 6, "projection_affinity")
        # A regular bounded prompt must still fail before opening the model.
        missing = path.with_suffix(".missing")
        ask(exe, [MODE, missing, "--steps", "2", *flag], b"abc", 6, "projection_affinity")
        serial = ask(exe, base, b"abc")
        require(ask(exe, [*base, "--projection-workers", "1"], b"abc") == serial, "one worker unchanged")
        for value in ("0", "3", "02", "-1"):
            ask(exe, [*base, "--projection-workers", value], b"abc", 2, "invalid_arguments")
        ask(exe, [*base, *flag, *flag], b"abc", 2, "invalid_arguments")
        ask(exe, ["--qwen2-decode-text", path, "--steps", "2", *flag], b"abc", 2, "invalid_arguments")
        if len(cpus) >= 2:
            os.sched_setaffinity(0, set(sorted(cpus)[:2]))
            parallel = ask(exe, [*base, *flag], b"abc")
            require(parallel["peak_payload_bytes"] <= 512 and parallel["live_payload_bytes"] == 0,
                    "both workers share the original payload limit")
            parallel.pop("peak_payload_bytes")
            serial.pop("peak_payload_bytes")
            require(parallel == serial and parallel["text"] == "AA", "exact 2-worker S26 frame")
    finally:
        os.sched_setaffinity(0, cpus)


if __name__ == "__main__":
    binary = Path(sys.argv[1]).resolve(strict=True)
    group = sys.argv[2]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "HIDDEN веса.gguf"
        {"behavior": behavior, "stopping": stopping, "rejects": rejects, "parallel": parallel}[group](binary, path)
    print("S26", group, "PASS")
