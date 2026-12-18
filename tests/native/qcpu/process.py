"""S24: exact domain failures, all logits, fixed-count IDs, isolation from text services."""

from __future__ import annotations

import os
import runpy
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
dense = runpy.run_path(str(HERE / "dense/process.py"))
ask, require = dense["ask"], dense["require"]
MODE = "--qwen2-decode-ids"


def fixture(separate=True, corrupt=None):
    raw, logical, _ = dense["fixture"](separate)
    start = b"output.weight" if separate else b"blk.0.attn_norm.weight"
    cursor = raw.index(start) - 8
    offsets = {}
    for _ in range(struct.unpack_from("<Q", raw, 8)[0]):
        size = struct.unpack_from("<Q", raw, cursor)[0]
        cursor += 8
        name = raw[cursor : cursor + size].decode("ascii")
        cursor += size
        rank = struct.unpack_from("<I", raw, cursor)[0]
        cursor += 4 + 8 * rank + 4
        offsets[name] = struct.unpack_from("<Q", raw, cursor)[0]
        cursor += 8
    payload = (cursor + 31) // 32 * 32
    data = bytearray(raw[:payload]) + bytes(len(raw) - payload)
    if corrupt:
        struct.pack_into("<f", data, payload + offsets[corrupt], float("nan"))
    return data, len(logical)


def run_ids(exe, model):
    data, size = fixture()
    model.write_bytes(data)
    args = [MODE, model, "--ids", "0,1,264", "--steps", "35"]
    cap = ["--work-bytes", "11888", "--window-bytes", "256", "--weight-bytes", str(size)]
    row = ask(exe, [*args, *cap])
    require(row["protocol"] == "titan-qwen2-ids/1" and row["profile"] == "qwen2-dense-cpu/1", "protocol")
    require(row["backend"] == "cpu" and row["generation"] is True and row["event"] == "result", "mode")
    require(row["prefill"] == 3 and row["decode"] == 34 and row["outputs"] == 35, "steps")
    require(row["kv_rows"] == 37 and row["history"] == 4 * 37 * 36 // 2, "KV")
    require(row["ids"] == [0] * 35 and "logits" not in row, "greedy")
    require(row["kv_bytes"] == 4736 and row["scratch_bytes"] == 7152, "buffers")
    require(row["work_bytes"] == 11888 and row["window_bytes"] == 256, "admission")
    require(0 < row["peak_payload_bytes"] <= 256 and row["live_payload_bytes"] == 0, "window")
    require(model.read_bytes() == data, "immutable")


def raw(exe, model):
    for separate in (False, True):
        model.write_bytes(fixture(separate)[0])
        args = [MODE, model, "--steps", "1", "--ids", "0"]
        row = ask(exe, [*args, "--logits"])
        require(row["ids"] == [0] and row["logits"] == [0] * 265, "all logits")
        require((row["kv_rows"], row["decode"], row["history"]) == (1, 0, 0), "no previous")
        require(ask(exe, args) == {k: v for k, v in row.items() if k != "logits"}, "opt-in")
        require(ask(exe, [*args[:2], "--logits", *args[2:]]) == row, "same request")
        read, write = os.pipe()
        os.close(read)
        try:
            p = subprocess.run([exe, *args], stdout=write, stderr=subprocess.PIPE, timeout=10, check=False)
            require(p.returncode == 4 and not p.stderr, "closed channel")
        finally:
            os.close(write)


def reject(exe, model):
    data, size = fixture()
    model.write_bytes(data)
    prefix = [MODE, model]
    ids = ["--ids", "1"]
    steps = ["--steps", "1"]
    base = prefix + ids + steps

    def bad(argv):
        ask(exe, argv, code=2, reason="invalid_arguments")

    for argv in (
        prefix[:1],
        prefix,
        prefix + ids,
        prefix + steps,
        base + ids,
        base + steps,
        base + ["--logits", "--logits"],
        base + ["--scan"],
        base + ["--unknown", "1"],
        base + ["--work-bytes"],
        [MODE, "", *ids, *steps],
    ):
        bad(argv)
    for invalid in ("", "01", "+1", "-1", " 1", "1 ", "1.0", "0x2", "x", str(1 << 32)):
        bad(prefix + ids + ["--steps", invalid])
        bad(prefix + steps + ["--ids", invalid])
    for invalid in (",", "1,", ",1", "1,,2", "1, 0", "1,00", "1,2,x", "0,1,4294967296"):
        bad(prefix + steps + ["--ids", invalid])
    for flag in ("--work-bytes", "--window-bytes", "--weight-bytes"):
        bad(base + [flag, "1", flag, "1"])
        for invalid in ("0", "01", "+1", "-1", "", "x", str(1 << 64)):
            bad(base + [flag, invalid])
    for args, why in [
        ([*steps, "--ids", "265"], "invalid_id"),
        ([*steps, "--ids", "1,4294967295"], "invalid_id"),
        ([*ids, "--steps", "0"], "invalid_steps"),
        ([*ids, "--steps", "257"], "invalid_steps"),
        ([*ids, "--steps", "38"], "context_exceeded"),
        ([*ids, *steps, "--window-bytes", "255"], "window_too_small"),
        ([*ids, *steps, "--weight-bytes", str(size - 1)], "weight_limit"),
        ([*ids, "--steps", "37", "--work-bytes", "11887"], "budget_exhausted"),
        ([*ids, *steps, "--work-bytes", str(1 << 31)], "invalid_limits"),
    ]:
        ask(exe, [*prefix, *args, "--logits"], code=6, reason=why)
    ask(exe, [MODE, model.with_suffix(".missing"), *ids, *steps], code=6, reason="model_not_found")
    model.write_bytes(fixture(corrupt="blk.0.attn_q.bias")[0])
    ask(exe, [*base, "--logits"], code=6, reason="nonfinite_weight")
    model.write_bytes(data[:40])
    ask(exe, base, code=6, reason="truncated_header")
    model.write_bytes(data)
    require(ask(exe, base)["ids"] == [0], "recovery")


def isolate(exe, model):
    model.write_bytes(fixture()[0])
    dense["bpe"]["isolation"](exe, model)
    suffix = ["--steps", "1", "--ids", "258"]
    ask(exe, [MODE, model.with_name("spm.gguf"), *suffix], code=6, reason="unsupported_architecture")
    require(ask(exe, [MODE, model, *suffix])["ids"] == [0], "explicit generation only")
    before = ask(exe, ["--qwen2-layout", model, "--positions", "1"])
    require(before["generation"] is False, "layout has not become inference")
    model.write_bytes(dense["fixture"](pre="qwen4")[0])
    ask(exe, [MODE, model, *suffix], code=6, reason="unsupported_tokenizer")


if __name__ == "__main__":
    binary = Path(sys.argv[1]).resolve(strict=True)
    group = sys.argv[2]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "HIDDEN веса.gguf"
        {"id": run_ids, "raw": raw, "reject": reject, "isolate": isolate}[group](binary, path)
    print("S24", group, "PASS")
