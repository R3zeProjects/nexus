"""Private S25 Q4_0 exact ordered experiment. No downloads, version or release changes."""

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
RAW074 = "6eac43e945d57dc30ef17fdcf433bbec4992359fa346cbea153f386adb355961"
SOURCE = "e286e06599fe2fde0dcf01251a813390f6c96600"
NATIVE_TREE = "c9db7cef583efb71dad8863b5171e74d53b33770"
ENV_KEY = "NEXUS_QCPU_Q4_ORDERED_TRIAL"


def process(argv, data, cpu, mode=None, limit=1 << 20, timeout=100):
    taskset = shutil.which("taskset", path=real.ENV["PATH"])
    real.required(taskset is not None, "taskset required")
    environment = dict(real.ENV)
    if mode is not None:
        environment[ENV_KEY] = mode
    with tempfile.TemporaryFile() as inp, tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        inp.write(data)
        inp.seek(0)
        start = time.perf_counter_ns()
        child = subprocess.Popen(
            [taskset, "-c", str(cpu), *map(str, argv)],
            env=environment,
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
        stdout, stderr = out.read(limit + 1), err.read(1 << 16)
        real.required(len(stdout) <= limit, "output cap exceeded")
        return (
            {
                "exit": child.returncode,
                "timeout": timed_out,
                "wall_ms": total,
                "cpu_ms": (usage.ru_utime + usage.ru_stime) * 1000,
                "rss_peak_kib": usage.ru_maxrss,
                "major_faults": usage.ru_majflt,
                "minor_faults": usage.ru_minflt,
                "stdout_sha256": hashlib.sha256(stdout).hexdigest(),
            },
            stdout,
            stderr,
        )


def native(worker, model, ids=None, weight=real.WEIGHT, window=real.WINDOW):
    limits = [
        "--steps",
        str(real.STEPS),
        "--window-bytes",
        str(window),
        "--work-bytes",
        str(real.WORK),
        "--weight-bytes",
        str(weight),
    ]
    if ids is not None:
        return [
            worker,
            "--qwen2-decode-ids",
            model,
            *limits,
            "--ids",
            ",".join(map(str, ids)),
            "--logits",
        ]
    return [
        worker,
        "--qwen2-decode-text",
        model,
        *limits,
        "--stop",
        "length",
        "--output",
        "bytes",
    ]


def ok(meta, stdout, stderr):
    real.required(meta["exit"] == 0 and not meta["timeout"], f"worker exit: {meta}, {stdout[:400]!r}")
    real.required(not stderr, "native stderr is not empty")
    lines = [json.loads(line) for line in stdout.splitlines()]
    real.required(len(lines) == 1 and lines[0].get("event") == "result", "not a single result frame")
    return lines[0]


def check_raw(args, model, case, ids, expected, prompt):
    data = prompt.encode("utf-8")
    a, sa, ea = process(native(args.worker, model, ids), b"", args.cpu, limit=8 << 20)
    b, sb, eb = process(native(args.trial, model, ids), b"", args.cpu, mode="1", limit=8 << 20)
    r = ok(a, sa, ea)
    rr = ok(b, sb, eb)
    real.required(
        sa == sb and a["stdout_sha256"] == b["stdout_sha256"],
        f"{case}: raw stock/trial logit-wire parity",
    )
    real.required(
        rr["protocol"] == r["protocol"] == "titan-qwen2-ids/1"
        and r["ids"] == expected["ids"]
        and r["prefill"] == len(ids)
        and r["decode"] == real.STEPS - 1
        and len(r["logits"]) == 151_936,
        "raw route/shape mismatch",
    )
    m, rows = real.child([args.raw074, model, str(real.STEPS)], data, args.cpu)
    legacy, why = real.validate("nexus_074_direct", m, rows, ids, expected)
    real.required(legacy is not None, f"{case}: raw 0.7.4 ID/bytes anchor: {why}")
    return {
        "stock_trial_full_stdout_equal": True,
        "final_logit_words": len(r["logits"]),
        "stock_trial_stdout_sha256": a["stdout_sha256"],
        "ids": r["ids"],
        "raw074_ids_bytes_equal": True,
        "raw074_input_ids": legacy["input_ids"],
        "raw074_output_ids": legacy["ids"],
        "raw074_bytes_hex": legacy["bytes_hex"],
        "raw074_context": legacy["context"],
        "raw074_full_logits": "NOT RUN: full logits not provided by fixed-length driver",
    }


def native_check(args, model, ids, expected, prompt, side):
    exe = args.worker if side == "stock" else args.trial
    m, std, err = process(
        native(exe, model), prompt.encode("utf-8"), args.cpu, mode="1" if side == "trial" else None
    )
    val = ok(m, std, err)
    qual, why = real.validate("engine_a_046", m, [val], ids, expected)
    real.required(qual is not None, f"{side}: {why}")
    return m, std


def median(samples, key):
    return statistics.median(m[key] for m in samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "worker", "trial", "public074", "raw074", "micro", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--trial-sha256", required=True)
    parser.add_argument("--micro-sha256", required=True)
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
    for name, pin in (
        ("worker", real.WORKER),
        ("trial", args.trial_sha256),
        ("public074", PUBLIC),
        ("raw074", RAW074),
        ("micro", args.micro_sha256),
    ):
        path, digest = real.acquire(getattr(args, name), pin)
        setattr(args, name, path)
        pins[name] = digest
    real.required(args.trial != args.worker and pins["trial"] != pins["worker"], "not a separate worker")
    published_path = BASE / "result-046-cpu.json"
    old = json.loads(published_path.read_text(encoding="utf-8"))
    real.required(
        old["model"]["sha256"] == real.MODEL_SHA
        and old["executable_sha256"]["public074"] == PUBLIC
        and old["executable_sha256"]["reference074"] == RAW074
        and old["executable_sha256"]["worker"] == real.WORKER,
        "prequalification provenance",
    )
    micro, micro_stdout, micro_stderr = process([args.micro, model], b"", args.cpu)
    real.required(micro["exit"] == 0 and not micro_stderr, f"microbench failed: {micro_stderr[:400]!r}")
    micro_rows = [json.loads(line) for line in micro_stdout.splitlines()]
    real.required(
        len(micro_rows) == 3
        and micro_rows[0]["event"] == "synthetic"
        and micro_rows[0]["edge_checks"] == 19
        and micro_rows[0]["identical_words"] > 0
        and all(row["event"] == "matrix" and row["identical_words"] > 0 for row in micro_rows[1:]),
        "missing microbench parity",
    )
    print("micro PASS: synthetic and two real Q4_0 matrices", file=sys.stderr, flush=True)

    args.reference074 = args.raw074
    args.upstream = None
    legacy = real.runner(args, model)
    out = {}
    aa_noise = []
    margins = []
    cpu_margins = []
    rss_extra = []
    for case, prompt in real.CASES.items():
        prev = old["cases"][case]
        raw074 = prev["admission"]["nexus_074_direct"]
        expected = prev["admission"]["engine_a_046"]
        ids = prev["input_ids"]
        token_meta, token_rows = real.child(
            [args.worker, "--qwen2-encode", model, "--special", "literal"], prompt.encode("utf-8"), args.cpu
        )
        real.required(
            token_meta["exit"] == 0 and real.only_result(token_rows)["token_ids"] == ids,
            f"stock input IDs mismatch for {case}",
        )
        raw = check_raw(args, model, case, ids, expected, prompt)
        print(f"{case} raw logit/ID parity PASS", file=sys.stderr, flush=True)
        record = {"prompt": prompt, "input_ids": ids, "raw": raw, "trials": []}
        aa0, sa = native_check(args, model, ids, expected, prompt, "stock")
        aa1, sb = native_check(args, model, ids, expected, prompt, "stock")
        real.required(sa == sb, "A/A stock frames changed")
        noise = max(aa0["wall_ms"], aa1["wall_ms"]) / min(aa0["wall_ms"], aa1["wall_ms"]) - 1
        aa_noise.append(noise)
        record["stock_stock_control"] = {"runs": [aa0, aa1], "unordered_wall_delta": noise}
        if case == "ascii":
            off, off_bytes = native_check(args, model, ids, expected, prompt, "trial_off")
            real.required(off_bytes == sa, "unset trial mode is not reference")
            record["trial_unset_reference"] = off
        for i in range(args.repeats):
            order = ("stock", "trial", "public074")
            order = order[i % 3 :] + order[: i % 3]
            measures = {}
            frames = {}
            for side in order:
                if side == "public074":
                    m, rows = legacy("nexus_074_public", prompt)
                    value, why = real.validate("nexus_074_public", m, rows, ids, expected, raw074)
                    real.required(value is not None, f"{case}/public074/{i + 1}: {why}")
                else:
                    m, frames[side] = native_check(args, model, ids, expected, prompt, side)
                measures[side] = m
            real.required(frames["stock"] == frames["trial"], "native text frame mismatch")
            a, b = measures["stock"], measures["trial"]
            gain = a["wall_ms"] / b["wall_ms"] - 1
            cpu_gain = a["cpu_ms"] / b["cpu_ms"] - 1
            rss_delta = b["rss_peak_kib"] - a["rss_peak_kib"]
            margins.append(gain)
            cpu_margins.append(cpu_gain)
            rss_extra.append(rss_delta)
            record["trials"].append(
                {
                    "order": order,
                    "measurements": measures,
                    "identical_full_frame": True,
                    "stock_over_trial_wall_minus_one": gain,
                    "stock_over_trial_cpu_minus_one": cpu_gain,
                    "trial_minus_stock_peak_kib": rss_delta,
                }
            )
            print(
                f"{case} {i + 1}/{args.repeats}: "
                + " ".join(f"{side}={m['wall_ms']:.1f}ms" for side, m in measures.items()),
                file=sys.stderr,
                flush=True,
            )
        record["median_ms"] = {
            side: {
                k: median([row["measurements"][side] for row in record["trials"]], k)
                for k in ("wall_ms", "cpu_ms", "rss_peak_kib")
            }
            for side in ("stock", "trial", "public074")
        }
        out[case] = record
    failures = {}
    for name, data, reason, kwargs in (
        ("short_weight_budget", b"Hello, world!", "weight_limit", {"weight": real.WEIGHT - 1}),
        ("invalid_input_utf8", b"\xff", "invalid_utf8", {}),
        ("short_window", b"Hello, world!", "window_too_small", {"window": 17}),
    ):
        frames = []
        for worker, mode in ((args.worker, None), (args.trial, "1")):
            m, stdout, stderr = process(native(worker, model, **kwargs), data, args.cpu, mode=mode)
            real.required(
                m["exit"] == 6 and not stderr and json.loads(stdout) == {"event": "error", "reason": reason},
                f"{name}: error handling changed",
            )
            frames.append(stdout)
        real.required(frames[0] == frames[1], f"{name}: error frame changed")
        failures[name] = {"reason": reason, "identical_stdout": True, "exit": 6}
    m, stdout, stderr = process(native(args.trial, model), b"Hello, world!", args.cpu, mode="unknown")
    real.required(
        m["exit"] == 6
        and not stderr
        and json.loads(stdout) == {"event": "error", "reason": "invalid_method"},
        "invalid trial selector did not reject explicitly",
    )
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
    threshold = max(0.10, max(aa_noise))
    qualifies = (
        args.repeats >= 3 and min(margins) > threshold and min(cpu_margins) > 0 and max(rss_extra) <= 1024
    )
    report = {
        "scope": "private Q4_0 exact ordered trial; not installed, not default, not a released speedup",
        "source": SOURCE,
        "native_tree_before_trial": NATIVE_TREE,
        "public074_source": real.BASE074,
        "candidate_version": "0.8.46",
        "executable_sha256": pins,
        "inputs_sha256": {
            "trial_patch": real.sha(HERE / "trial.patch"),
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
            "quality": "exact IDs/bytes/final raw .46 logits on the small corpus; no general quality claim",
            "logical_gate": ">=3 repeats/case; every paired stock/trial wall gain > max(10%, biggest stock-stock delta); "
            "every paired CPU gain positive and peak RSS increases by at most 1 MiB",
            "legacy_phase_comparison": "NOT RUN: non-equivalent internal timing boundaries",
            "physical_io": "NOT RUN",
        },
        "gate": {
            "threshold": threshold,
            "largest_aa_noise": max(aa_noise),
            "minimum_wall_gain": min(margins),
            "minimum_cpu_gain": min(cpu_margins),
            "max_rss_extra_kib": max(rss_extra),
            "qualifies_for_next_review": qualifies,
        },
        "micro": micro_rows,
        "cases": out,
        "error_parity": failures,
        "invalid_trial_selector": "invalid_method",
    }
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
