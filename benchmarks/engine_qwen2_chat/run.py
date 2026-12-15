"""Matched one-shot Qwen2.5 chat comparison; uses supplied local weights and executables only."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

MODEL_REVISION = "9217f5db79a29953eb74d5343926648285ec7e67"
MODEL_SHA = "7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed"
BASE074 = "ca8ba5dcb3c320b23a0d600673d9ead735b5af7b"
ENV = {"PATH": "/usr/bin:/bin", "LC_ALL": "C.UTF-8"}
PROMPT = "2 + 2 ="
SYSTEM = "Answer briefly."
LIMITS = ["--window-bytes", "1048576", "--work-bytes", "134217728", "--weight-bytes", "422782464"]


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def child(argv, data, cpu, seconds=100):
    taskset = shutil.which("taskset", path=ENV["PATH"])
    require(taskset is not None, "taskset required")
    with tempfile.TemporaryFile() as inp, tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        inp.write(data)
        inp.seek(0)
        tick = time.perf_counter_ns()
        process = subprocess.Popen(
            [taskset, "-c", str(cpu), *map(str, argv)], stdin=inp, stdout=out, stderr=err,
            env=ENV, start_new_session=True,
        )
        until = time.monotonic() + seconds
        timed_out = False
        while True:
            pid, status, usage = os.wait4(process.pid, os.WNOHANG)
            if pid:
                break
            if time.monotonic() >= until:
                timed_out = True
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                _, status, usage = os.wait4(process.pid, 0)
                break
            time.sleep(0.005)
        process.returncode = os.waitstatus_to_exitcode(status)
        wall = (time.perf_counter_ns() - tick) / 1e6
        require(not timed_out, "timeout; no timed pair admitted")
        require(process.returncode == 0, f"{Path(argv[0]).name} exit {process.returncode}")
        out.seek(0)
        stdout = out.read(1 << 20)
        rows = [json.loads(line) for line in stdout.splitlines()]
        return rows, {
            "wall_ms": wall,
            "cpu_ms": (usage.ru_utime + usage.ru_stime) * 1000,
            "rss_peak_kib": usage.ru_maxrss,
            "major_faults": usage.ru_majflt,
            "minor_faults": usage.ru_minflt,
            "involuntary_switches": usage.ru_nivcsw,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("model", "candidate", "previous", "legacy", "stock-vocab", "stock-source", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("candidate-sha", "previous-sha", "legacy-sha", "stock-vocab-sha", "candidate-source", "previous-source"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--repeats", type=int, choices=range(3, 10), default=3)
    a = parser.parse_args()
    require(a.cpu in os.sched_getaffinity(0), "requested CPU is unavailable")
    require(not a.out.exists(), "choose a new report")
    paths = {}
    for name in ("model", "candidate", "previous", "legacy", "stock_vocab"):
        f = getattr(a, name).resolve(strict=True)
        expected = MODEL_SHA if name == "model" else getattr(a, name + "_sha")
        require(sha(f) == expected, f"unexpected {name} sha")
        paths[name] = f
    model = paths["model"]
    before = model.stat()
    require(before.st_size == 428_730_208, "unexpected model size")
    legacy_source = subprocess.check_output(
        ["git", "-C", str(a.stock_source), "rev-parse", "HEAD"], text=True
    ).strip()
    require(legacy_source == BASE074, "wrong historical source")
    legacy_flags = [
        paths["legacy"], "--model", model, "--ctx", "128", "--threads", "1", "--threads-batch", "1",
        "--batch", "1", "--ubatch", "1", "--k-cache", "f32", "--v-cache", "f32", "--no-repack", "--no-reuse",
        "--answers-mib", "0", "--snapshots-mib", "0", "--weight-only", "reference",
    ]

    literal = PROMPT.encode()
    guide = SYSTEM.encode()
    [stock_ids], _ = child([paths["stock_vocab"], model, "chat", SYSTEM], literal, a.cpu)
    candidate_frame = (
        f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{PROMPT}"
        "<|im_end|>\n<|im_start|>assistant\n"
    ).encode()
    [old_tokens], _ = child([paths["previous"], "--qwen2-encode", model, "--special", "all"], candidate_frame, a.cpu)
    require(old_tokens["token_ids"] == stock_ids, "different prefill IDs")
    ids = ",".join(map(str, stock_ids))
    request = {"id": 1, "op": "generate", "prompt": PROMPT, "system": SYSTEM, "chat": True, "max_tokens": 1,
               "cache": False, "reuse": False, "stream": False, "timeout_ms": 90000}
    scripts = {
        "s26": ([paths["candidate"], "--qwen2-chat", model, "--steps", "1", "--stop", "length",
                 "--system-bytes", str(len(guide)), "--output", "bytes", *LIMITS], guide + literal),
        "s25_preframed": ([paths["previous"], "--qwen2-decode-ids", model, "--steps", "1", "--ids", ids, *LIMITS], b""),
        "v074_chat": (legacy_flags, (json.dumps(request) + '\n{"op":"quit"}\n').encode()),
    }
    samples = {name: [] for name in scripts}
    reference = None
    for repeat in range(a.repeats + 1):
        block = {}
        order = list(scripts)
        if repeat % 2:
            order.reverse()
        for name in order:
            argv, data = scripts[name]
            rows, stats = child(argv, data, a.cpu)
            [row] = [r for r in rows if r.get("event") == "result"]
            require(row["finish_reason"] == "length", "EOS mismatch; pair not admitted")
            if name == "v074_chat":
                [ready] = [r for r in rows if r.get("event") == "ready"]
                require(ready["backend"] == "CPU" and ready["weight_only"] == "reference", "wrong .74 profile")
                require(ready["threads"] == ready["threads_batch"] == 1, "wrong .74 threads")
                require(row["input_tokens"] == row["prompt_tokens_evaluated"] == len(stock_ids), "wrong .74 prefill")
                require(row["reused_tokens"] == 0, "unexpected reuse")
                selected, data_hex = row["token_ids"], row["output"].encode().hex()
                stats["effective_ctx"] = ready["n_ctx"]
            else:
                require(row["prefill"] == len(stock_ids) and row["decode"] == 0, "different native prefill")
                selected, data_hex = row["ids"], row.get("bytes_hex")
                stats.update(window_bytes=row["window_bytes"], work_bytes=row["work_bytes"])
            block[name] = dict(stats, token_ids=selected, bytes_hex=data_hex, order=order.index(name))
        prev = block["s25_preframed"]
        if repeat == 0:
            [rendered], _ = child(
                [paths["previous"], "--qwen2-render", model], ",".join(map(str, prev["token_ids"])).encode(), a.cpu
            )
            previous_hex = rendered["bytes_hex"]
        prev["bytes_hex"] = previous_hex
        require(
            all((record["token_ids"], record["bytes_hex"]) ==
                (block["s26"]["token_ids"], block["s26"]["bytes_hex"]) for record in block.values()),
            "nonidentical continuation; no comparable timing",
        )
        if repeat == 0:
            reference = {
                "input_ids": stock_ids,
                "output_ids": block["s26"]["token_ids"],
                "output_hex": block["s26"]["bytes_hex"],
            }
        else:
            require(block["s26"]["token_ids"] == reference["output_ids"], "nonrepeatable continuation")
            for name, row in block.items():
                samples[name].append(row)
        print(f"comparison block {repeat}/{a.repeats} verified", flush=True, file=sys.stderr)
    after = model.stat()
    require(
        (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) ==
        (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns) and sha(model) == MODEL_SHA,
        "model changed",
    )
    for name in ("candidate", "previous", "legacy", "stock_vocab"):
        require(sha(paths[name]) == getattr(a, name + "_sha"), f"{name} changed")
    result = {
        "scope": "one real Qwen2.5 chat turn; fixed one greedy token; CPU, v0.7.4 and explicit preframed S25",
        "model_revision": MODEL_REVISION, "model_size": before.st_size, "model_sha256": MODEL_SHA,
        "candidate_source": a.candidate_source, "previous_source": a.previous_source, "legacy_source": BASE074,
        "executable_sha256": {name: getattr(a, name + "_sha") for name in ("candidate", "previous", "legacy", "stock_vocab")},
        "cpu": a.cpu, "architecture": os.uname().machine, "kernel": os.uname().release, "threads": 1,
        "prefill_and_output": reference,
        "system": SYSTEM, "prompt": PROMPT, "new_process": True, "model_pages": "warmed by pinning and qualification",
        "samples": samples, "p95": "NOT RUN; insufficient samples",
        "median": {name: {key: statistics.median(row[key] for row in rows) for key in
                          ("wall_ms", "cpu_ms", "rss_peak_kib")} for name, rows in samples.items()},
    }
    a.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["median"], indent=2))


if __name__ == "__main__":
    main()
