"""Resident, non-streaming v0.7.4 vs standalone CPU. Always compare *external* request latency."""

import json
import os
import runpy
import select
import subprocess
import time
from pathlib import Path

BASE = "ca8ba5dcb3c320b23a0d600673d9ead735b5af7b"
kit = runpy.run_path(str(Path(__file__).with_name("run.py")))
digest, identify = kit["digest"], kit["identify"]


def check_ready(row, role, policy):
    if role == "A":
        required = {
            "event": "ready",
            "product": "nexus-engine",
            "backend": "CPU",
            "flow_protocol": 2,
            "threads": 1,
            "threads_batch": 1,
            "weight_only": policy,
            "reuse": False,
            "repack": False,
            "requested_k_cache": "f32",
            "requested_v_cache": "f32",
        }
    else:
        required = {
            "event": "ready",
            "protocol": "titan-session/1",
            "backend": "cpu",
            "profile": "direct",
            "history": False,
            "cross_request_kv": False,
            "vocabulary": 32000,
            "context": 128,
        }
    for key, value in required.items():
        if row.get(key) != value:
            raise ValueError(f"{role}: unexpected {key} at startup ({row.get('reason')})")


def check_reply(row, role, number, length, steps):
    if (
        row.get("event") != "result"
        or row["id"] != number
        or row["input_tokens"] != length
        or row["generated_tokens"] != steps
        or row["finish_reason"] != "length"
        or len(row["token_ids"]) != steps
        or not row["output"]
    ):
        raise ValueError(f"{role}: unexpected result ({row.get('reason')})")
    if role == "A":
        if row["generator_calls"] != 1 or row["reused_tokens"] or row["prompt_tokens_evaluated"] != length:
            raise ValueError("unexpected legacy cache/reuse")
    elif not row["generation"] or row["completed"] != number or row["live_payload_bytes"]:
        raise ValueError("unexpected standalone session state")


def parity(rows, expected):
    return all(r["ids"] == expected and r["output"] == rows[0]["output"] for r in rows)


def snapshot(pid, cpu):
    proc = Path("/proc") / str(pid)
    status = dict(line.split(":", 1) for line in (proc / "status").read_text().splitlines())
    threads = int(status["Threads"])
    peak, unit = status["VmHWM"].split()
    if threads != 1 or unit != "kB" or int(peak) <= 0 or os.sched_getaffinity(pid) != {cpu}:
        raise ValueError(f"unverified resident CPU, threads ({threads}) or RSS")
    try:
        counters = dict(line.split(":", 1) for line in (proc / "io").read_text().splitlines())
        storage = int(counters["read_bytes"])
    except (OSError, KeyError):
        storage = None
    return threads, int(peak) * 1024, storage


def frame(pipe):
    """Both workers send exactly one line at a time; no unbounded wait for a broken producer."""
    data = bytearray()
    end = time.monotonic() + 120
    while len(data) < 1 << 20:
        remaining = end - time.monotonic()
        if remaining <= 0 or not select.select([pipe], [], [], remaining)[0]:
            raise TimeoutError("resident worker deadline")
        chunk = os.read(pipe.fileno(), 65536)
        if not chunk:
            raise ValueError("unexpected worker EOF")
        data.extend(chunk)
        if b"\n" in chunk:
            if data.count(b"\n") != 1 or not data.endswith(b"\n") or len(data) > 1 << 20:
                break
            return data
    raise ValueError("invalid or oversized resident response")


def command(worker, role, model, policy):
    if role == "B":
        return [worker, "--serve-v1", model, "--profile", "direct"]
    return [
        worker,
        "--model",
        model,
        "--ctx",
        "128",
        "--threads",
        "1",
        "--threads-batch",
        "1",
        "--batch",
        "16",
        "--ubatch",
        "16",
        "--weight-only",
        policy,
        "--k-cache",
        "f32",
        "--v-cache",
        "f32",
        "--answers-mib",
        "0",
        "--no-repack",
        "--no-reuse",
    ]


def session(args, worker, role, model, prompt, length):
    argv = command(worker, role, model, args.weight_only)
    rows = []
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    start = time.perf_counter_ns()
    with subprocess.Popen(
        argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env, bufsize=0
    ) as child:
        try:
            line = frame(child.stdout)
            startup = time.perf_counter_ns() - start
            ready = json.loads(line)
            check_ready(ready, role, args.weight_only)
            for number, mode in enumerate(("cold", "warm"), 1):
                request = {"op": "generate", "id": number, "prompt": prompt, "max_tokens": args.steps}
                if role == "A":
                    request.update(chat=False, stream=False, reset=True, cache=False, reuse=False)
                payload = json.dumps(request).encode() + b"\n"
                before, _, disk = snapshot(child.pid, args.cpu)
                start = time.perf_counter_ns()
                child.stdin.write(payload)
                line = frame(child.stdout)
                elapsed = time.perf_counter_ns() - start
                after, peak, end_disk = snapshot(child.pid, args.cpu)
                row = json.loads(line)
                check_reply(row, role, number, length, args.steps)
                measured = disk is not None and end_disk is not None and end_disk >= disk
                rows.append(
                    {
                        "mode": mode,
                        "role": role,
                        "threads_before": before,
                        "threads_after": after,
                        "startup_ns": startup if number == 1 else None,
                        "request_ns": elapsed,
                        "vmhwm_bytes": peak,
                        "read_bytes": end_disk - disk if measured else None,
                        "ids": row["token_ids"],
                        "output": row["output"],
                        "context": ready["n_ctx"] if role == "A" else ready["context"],
                    }
                )
            child.stdin.write(b'{"op":"quit"}\n')
            if child.wait(timeout=10) != 0:
                raise ValueError(f"{role}: nonzero exit")
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
    return rows
