"""Measure the untouched .46 worker versus a separately built, local-only S25 probe."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
SPEC = importlib.util.spec_from_file_location("real_qwen25", BASE / "run.py")
assert SPEC is not None and SPEC.loader is not None
real = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(real)
PUBLIC = "9b3f6e533ac98c866849294cc8e083c70dbb958c0616f6a490ebbe50277b08cc"
SOURCE = "fd52b26e9263cc9c3f5b25bad2393d570fd0852e"
NATIVE_TREE = "c9db7cef583efb71dad8863b5171e74d53b33770"
PHASES = (
    "outside",
    "input",
    "catalog",
    "vocabulary",
    "tokenize",
    "plan",
    "kv_init",
    "prefill",
    "decode",
    "verify",
    "render",
    "wire",
)
SITES = ("row", "block_q4_0", "block_other", "output")
METRICS = ("ns", "calls", "read_ns", "read_calls", "read_bytes", "verify_ns", "verify_calls")


def process(argv, data, cpu, timeout=100):
    taskset = shutil.which("taskset", path=real.ENV["PATH"])
    real.required(taskset is not None, "taskset required")
    with tempfile.TemporaryFile() as inp, tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        inp.write(data)
        inp.seek(0)
        start = time.perf_counter_ns()
        child = subprocess.Popen(
            [taskset, "-c", str(cpu), *map(str, argv)],
            env=real.ENV,
            stdin=inp,
            stdout=out,
            stderr=err,
            start_new_session=True,
        )
        until = time.monotonic() + timeout
        timed_out = False
        while True:
            pid, status, usage = os.wait4(child.pid, os.WNOHANG)
            if pid:
                break
            if time.monotonic() >= until:
                timed_out = True
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                _, status, usage = os.wait4(child.pid, 0)
                break
            time.sleep(0.005)
        child.returncode = os.waitstatus_to_exitcode(status)
        total = (time.perf_counter_ns() - start) / 1e6
        out.seek(0)
        err.seek(0)
        stdout, stderr = out.read(1 << 20), err.read(1 << 20)
        return (
            {
                "exit": child.returncode,
                "timeout": timed_out,
                "wall_ms": total,
                "user_ms": usage.ru_utime * 1000,
                "sys_ms": usage.ru_stime * 1000,
                "rss_peak_kib": usage.ru_maxrss,
                "major_faults": usage.ru_majflt,
                "minor_faults": usage.ru_minflt,
                "stdout_sha256": hashlib.sha256(stdout).hexdigest(),
            },
            stdout,
            stderr,
        )


def native(worker, model, weight=real.WEIGHT, window=real.WINDOW):
    return [
        worker,
        "--qwen2-decode-text",
        model,
        "--steps",
        str(real.STEPS),
        "--stop",
        "length",
        "--output",
        "bytes",
        "--window-bytes",
        str(window),
        "--work-bytes",
        str(real.WORK),
        "--weight-bytes",
        str(weight),
    ]


def metrics(row):
    real.required(
        set(row) == set(METRICS) and all(type(value) is int and value >= 0 for value in row.values()),
        "invalid metric schema",
    )
    real.required(row["read_ns"] + row["verify_ns"] <= row["ns"], "I/O time exceeds enclosing phase/site")
    real.required(not row["read_bytes"] or row["read_calls"], "bytes without provider read")
    real.required(not row["read_ns"] or row["read_calls"], "read timing without call")
    real.required(not row["verify_ns"] or row["verify_calls"], "verify timing without call")


def verify_probe(trace, ids, result, wall_ms):
    real.required(
        trace["profile"] == "s25-local-v1" and trace["input_ids"] == ids and trace["input_count"] == len(ids),
        "truncated/different probe input tokens",
    )
    phases = trace["phases"]
    real.required(set(phases) == set(PHASES) and set(trace["sites"]) == {"prefill", "decode"}, "phase shape")
    for cell in phases.values():
        metrics(cell)
    real.required(sum(m["ns"] for m in phases.values()) <= wall_ms * 1e6, "phases overlap or exceed wall")
    real.required(phases["input"]["calls"] == phases["catalog"]["calls"] == 1, "initialization count")
    real.required(phases["vocabulary"]["calls"] == phases["tokenize"]["calls"] == 1, "tokenizer count")
    real.required(phases["plan"]["calls"] == phases["kv_init"]["calls"] == 1, "graph setup count")
    real.required(phases["render"]["calls"] == phases["wire"]["calls"] == 1, "finalization count")
    real.required(phases["verify"]["calls"] == 3, "final verification count")
    real.required(phases["outside"] == dict.fromkeys(METRICS, 0), "unclassified source work")
    ns = 0
    for stage, logits in (("prefill", 1), ("decode", real.STEPS - 1)):
        phase, cells = phases[stage], trace["sites"][stage]
        n = result[stage]
        real.required(set(cells) == set(SITES) and phase["calls"] == n, "graph sites/positions")
        for cell in cells.values():
            metrics(cell)
        real.required(sum(m["ns"] for m in cells.values()) <= phase["ns"], "overlapping sites")
        for metric in ("read_ns", "read_calls", "read_bytes", "verify_ns", "verify_calls"):
            real.required(sum(m[metric] for m in cells.values()) == phase[metric], f"unclassified {metric}")
        real.required(cells["output"]["calls"] == logits, "output projection count")
        real.required(
            cells["block_q4_0"]["calls"] + cells["block_other"]["calls"] == 24 * 7 * n,
            "decoder layer matrix count",
        )
        real.required(
            cells["row"]["calls"] == (1 + 24 * 5) * n + logits, "embedding, bias and norm row count"
        )
        ns += phase["ns"]
    real.required(ns > 0, "missing graph timing")


def tracer():
    trace = shutil.which("strace", path=real.ENV["PATH"])
    if trace is None:
        return {"strace": "NOT RUN: absent", "worker_syscall_trace": "NOT RUN"}
    try:
        can_trace = subprocess.run(
            [trace, "-qq", "-c", "-e", "trace=read,pread64,newfstatat,lseek", "--", "/bin/true"],
            env=real.ENV,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"strace_control": "TIMEOUT", "worker_syscall_trace": "NOT RUN"}
    return {
        "strace_control_exit": can_trace.returncode,
        "strace_control_stderr": can_trace.stderr.strip(),
        "worker_syscall_trace": "NOT RUN: blocked by control"
        if can_trace.returncode
        else "NOT RUN: diagnostic SourceV1 counters only",
        "perf": "NOT RUN: no binary" if not shutil.which("perf", path=real.ENV["PATH"]) else "NOT RUN",
    }


def median_by(rows, key):
    return statistics.median(row[key] for row in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "worker", "probe", "public074", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--probe-sha256", required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--repeats", type=int, default=3, choices=(1, 2, 3, 4, 5))
    args = parser.parse_args()
    real.required(args.cpu in os.sched_getaffinity(0), "unavailable CPU")
    model = args.model.resolve(strict=True)
    before = model.stat()
    real.required(
        model.is_file() and before.st_size == real.MODEL_BYTES and real.sha(model) == real.MODEL_SHA,
        "model pin mismatch",
    )
    pins = {}
    for name, pin in (("worker", real.WORKER), ("probe", args.probe_sha256), ("public074", PUBLIC)):
        path, digest = real.acquire(getattr(args, name), pin)
        setattr(args, name, path)
        pins[name] = digest
    real.required(args.probe != args.worker and pins["probe"] != pins["worker"], "not a separate probe")
    published_path = BASE / "result-046-cpu.json"
    old = json.loads(published_path.read_text(encoding="utf-8"))
    real.required(
        old["model"]["sha256"] == real.MODEL_SHA
        and old["executable_sha256"]["public074"] == PUBLIC
        and old["executable_sha256"]["worker"] == real.WORKER,
        "prequalification provenance",
    )
    traceability = tracer()
    args.reference074 = args.upstream = None  # public baseline only; never use the direct driver for wall.
    legacy = real.runner(args, model)
    out = {}
    for case, prompt in real.CASES.items():
        prev = old["cases"][case]
        raw074 = prev["admission"]["nexus_074_direct"]
        expected = prev["admission"]["engine_a_046"]
        ids = prev["input_ids"]
        data = prompt.encode("utf-8")
        token_meta, token_rows = real.child(
            [args.worker, "--qwen2-encode", model, "--special", "literal"], data, args.cpu
        )
        real.required(
            token_meta["exit"] == 0 and real.only_result(token_rows)["token_ids"] == ids,
            f"stock input IDs mismatch for {case}",
        )
        case_data = {
            "prompt": prompt,
            "input_ids": ids,
            "output_ids": expected["ids"],
            "output_bytes_hex": expected["bytes_hex"],
            "trials": [],
        }
        for i in range(args.repeats):
            # Rotate order, starting the fresh comparison from the published worker.
            order = ("stock", "probe", "public074")
            order = order[i % 3 :] + order[: i % 3]
            measures = {}
            frames = {}
            probe = None
            for side in order:
                if side == "public074":
                    m, rows = legacy("nexus_074_public", prompt)
                    value, why = real.validate("nexus_074_public", m, rows, ids, expected, raw074)
                    real.required(value is not None, f"{case}/{side}/{i + 1}: {why}")
                else:
                    worker = args.worker if side == "stock" else args.probe
                    m, stdout, stderr = process(native(worker, model), data, args.cpu)
                    rows = [json.loads(line) for line in stdout.splitlines()]
                    value, why = real.validate("engine_a_046", m, rows, ids, expected)
                    real.required(value is not None, f"{case}/{side}/{i + 1}: {why}")
                    frames[side] = stdout
                    if side == "probe":
                        probe = json.loads(stderr)
                        verify_probe(probe, ids, real.only_result(rows), m["wall_ms"])
                    else:
                        real.required(not stderr, "untouched worker emitted diagnostics")
                measures[side] = m
            real.required(frames["stock"] == frames["probe"], "protocol stdout changed")
            real.required(probe is not None, "missing probe output")
            case_data["trials"].append({"order": order, "measurements": measures, "probe": probe})
            print(
                f"{case} {i + 1}/{args.repeats}: "
                + " ".join(f"{side}={m['wall_ms']:.1f}ms" for side, m in measures.items()),
                file=sys.stderr,
                flush=True,
            )
        ts = case_data["trials"]
        case_data["external_wall_median_ms"] = {
            side: median_by([t["measurements"][side] for t in ts], "wall_ms")
            for side in ("stock", "probe", "public074")
        }
        case_data["paired_probe_overhead_pct"] = [
            100 * (t["measurements"]["probe"]["wall_ms"] / t["measurements"]["stock"]["wall_ms"] - 1)
            for t in ts
        ]
        out[case] = case_data
    failures = {}
    for name, data, reason, kwargs in (
        ("short_weight_budget", b"Hello, world!", "weight_limit", {"weight": real.WEIGHT - 1}),
        ("invalid_input_utf8", b"\xff", "invalid_utf8", {}),
        ("invalid_window_limit", b"Hello, world!", "invalid_limits", {"window": (64 << 20) + 1}),
    ):
        frames = []
        for worker in (args.worker, args.probe):
            m, stdout, stderr = process(native(worker, model, **kwargs), data, args.cpu)
            real.required(
                m["exit"] == 6 and not stderr and json.loads(stdout) == {"event": "error", "reason": reason},
                f"{name}: error handling changed",
            )
            frames.append(stdout)
        real.required(frames[0] == frames[1], f"{name}: error frame changed")
        failures[name] = {"reason": reason, "identical_stdout": True, "exit": 6}
    after = model.stat()
    real.required(
        (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
        == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
        and real.sha(model) == real.MODEL_SHA,
        "model changed",
    )
    for name, pin in pins.items():
        real.required(real.sha(getattr(args, name)) == pin, "executable changed")
    host_name = next(
        line.partition(":")[2].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )
    report = {
        "scope": "local diagnostics, not a released executable or performance improvement",
        "source": SOURCE,
        "native_tree_before_probe": NATIVE_TREE,
        "public074_source": real.BASE074,
        "candidate_version": "0.8.46",
        "executable_sha256": pins,
        "inputs_sha256": {
            "instrument_patch": real.sha(HERE / "instrument.patch"),
            "runner": real.sha(HERE / "run.py"),
            "qualification_report": real.sha(published_path),
        },
        "model": {"sha256": real.MODEL_SHA, "size_bytes": real.MODEL_BYTES, "revision": real.MODEL_REF},
        "host": {
            "cpu_model": host_name,
            "cpu": args.cpu,
            "kernel": platform.release(),
            "architecture": platform.machine(),
        },
        "design": {
            "trials_per_case_per_side": args.repeats,
            "threads": 1,
            "steps": real.STEPS,
            "stop": "length",
            "output": "bytes",
            "kv": "F32",
            "window_bytes": real.WINDOW,
            "work_bytes": real.WORK,
            "weight_bytes": real.WEIGHT,
            "wall": "spawn through wait4, warmed file pages, one-shot, not TTFT",
            "probe_timers": "monotonic ns, nested sites and source timings are included in phase timings",
            "source": "completed catalog::File span bytes and call times, not syscall counts or disk I/O",
            "stock_phase_latencies": "NOT RUN: no probes in shipped worker",
            "public074_phase_comparison": "NOT RUN: different internal boundaries, only fresh whole-process A/B",
            "unpack_vs_reduce": "NOT RUN: ordered decode and reduction are not separately timed by this probe",
            "quality": "exact IDs/bytes smoke only",
        },
        "trace_availability": traceability,
        "cases": out,
        "error_parity": failures,
    }
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
