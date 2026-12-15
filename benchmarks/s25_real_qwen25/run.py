"""Small, pinned, local real-model QA and matched one-shot measurements. No downloads."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

MODEL_BYTES = 428_730_208
MODEL_SHA = "7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed"
BASE074 = "ca8ba5dcb3c320b23a0d600673d9ead735b5af7b"
UPSTREAM = "d9ff34d6f8979c4654180252287d425a8701cd65"
WORKER = "09677820772729dc5226a333efa18c7066cdc2baf2e651a572deb67b9fcbe971"
WHEEL = "60f4ce0bab67fd39ccc93b1b657aa05ec915915c8b9ac3f084f73006e2a86e4c"
MODEL_REF = "9217f5db79a29953eb74d5343926648285ec7e67"
CASES = {"ascii": "Hello, world!", "unicode_ru": "Привет, мир!", "arithmetic": "2 + 2 ="}
STEPS = 3
WINDOW = 1 << 20
WORK = 128 << 20
WEIGHT = 422_782_464
ENV = {"PATH": "/usr/bin:/bin", "LC_ALL": "C.UTF-8"}
WRAPPER = """
import importlib.metadata as m,json,sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns
from nexus_simple.qwen2_cpu import Qwen2CPU
assert sys.flags.isolated and sys.prefix != sys.base_prefix
assert m.version("nexus_simple")=="0.8.46"
w,p,pin,stop,output=sys.argv[1:]
client=Qwen2CPU(worker=Path(w),model=Path(p),sha256=pin,timeout_ms=90000,
                window_bytes=1048576,work_bytes=134217728,weight_bytes=422782464)
prompt=sys.stdin.buffer.read().decode("utf-8")
start=perf_counter_ns()
try:
    r=asdict(client.generate(prompt,max_tokens=3,stop=stop,output=output))
except Exception as exc:
    print(json.dumps({"exception":type(exc).__name__,"code":getattr(exc,"code",None)}))
    raise SystemExit(6)
t=(perf_counter_ns()-start)/1e6
x=r.pop("output")
r["bytes_hex"]=(x if isinstance(x,bytes) else x.encode("utf-8")).hex()
print(json.dumps({"generate_call_ms":t,"wheel_version":m.version("nexus_simple"),**r}))
"""


def required(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def acquire(path, expected=None):
    f = path.resolve(strict=True)
    required(f.is_file() and os.access(f, os.X_OK), "a pinned executable is required")
    h = sha(f)
    required(not expected or h == expected, "executable hash mismatch")
    return f, h


def kernel_io(pid):
    try:
        # Sampling before wait4 sometimes sees the final counters on a zombie.
        stat = Path(f"/proc/{pid}/stat").read_text()
        fields = Path(f"/proc/{pid}/io").read_text().splitlines()
        io = {k.rstrip(":"): int(v) for k, v in (line.split() for line in fields)}
        return {
            "rchar": io["rchar"],
            "read_bytes": io["read_bytes"],
            "zombie_sample": stat.rsplit(") ", 1)[1][0] == "Z",
        }
    except (OSError, KeyError, ValueError, IndexError):
        return None


def child(argv, data, cpu, seconds=100):
    require_taskset = shutil.which("taskset", path=ENV["PATH"])
    required(require_taskset is not None, "taskset required")
    with tempfile.TemporaryFile() as inp, tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        inp.write(data)
        inp.seek(0)
        t0 = time.perf_counter_ns()
        process = subprocess.Popen(
            [require_taskset, "-c", str(cpu), *map(str, argv)],
            stdin=inp,
            stdout=out,
            stderr=err,
            env=ENV,
            start_new_session=True,
        )
        until = time.monotonic() + seconds
        last_io = None
        timed_out = False
        while True:
            last_io = kernel_io(process.pid) or last_io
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
        total = (time.perf_counter_ns() - t0) / 1e6
        out.seek(0)
        err.seek(0)
        stdout, stderr = out.read(1 << 20), err.read(1 << 20)
        result = {
            "exit": process.returncode,
            "timed_out": timed_out,
            "wall_ms": total,
            "cpu_ms": (usage.ru_utime + usage.ru_stime) * 1000,
            "rss_peak_kib": usage.ru_maxrss,
            "major_faults": usage.ru_majflt,
            "minor_faults": usage.ru_minflt,
            "proc_io_snapshot": last_io,
        }
        try:
            rows = [json.loads(line) for line in stdout.splitlines()]
        except (json.JSONDecodeError, UnicodeDecodeError):
            rows = []
        log = stderr.decode("utf-8", errors="replace")
        result["kv_f32_observed"] = "K (f32)" in log and "V (f32)" in log
        errors = [row for row in rows if row.get("event") in {"fatal", "error"} or "exception" in row]
        if errors:
            result["rejection"] = [
                {k: v for k, v in row.items() if k in {"event", "reason", "code", "exception"}}
                for row in errors
            ]
        elif process.returncode:
            result["rejection"] = (
                "subprocess_timeout" if timed_out else "nonzero_exit_without_structured_error"
            )
        return result, rows


def only_result(rows):
    results = [r for r in rows if r.get("event") == "result"]
    return results[0] if len(results) == 1 else {}


def runner(args, model):
    candidate = [
        args.worker,
        "--qwen2-decode-text",
        model,
        "--steps",
        str(STEPS),
        "--stop",
        "length",
        "--output",
        "bytes",
        "--window-bytes",
        str(WINDOW),
        "--work-bytes",
        str(WORK),
        "--weight-bytes",
        str(WEIGHT),
    ]
    legacy = [
        args.public074,
        "--model",
        model,
        "--ctx",
        "128",
        "--threads",
        "1",
        "--threads-batch",
        "1",
        "--batch",
        "1",
        "--ubatch",
        "1",
        "--k-cache",
        "f32",
        "--v-cache",
        "f32",
        "--no-repack",
        "--no-reuse",
        "--answers-mib",
        "0",
        "--snapshots-mib",
        "0",
        "--weight-only",
        "reference",
    ]

    def go(side, prompt):
        data = prompt.encode("utf-8")
        if side == "engine_a_046":
            return child(candidate, data, args.cpu)
        if side == "nexus_074_public":
            request = {
                "id": 1,
                "op": "generate",
                "prompt": prompt,
                "chat": False,
                "max_tokens": STEPS,
                "cache": False,
                "reuse": False,
                "stream": False,
                "timeout_ms": 90000,
            }
            return child(legacy, (json.dumps(request) + '\n{"op":"quit"}\n').encode(), args.cpu)
        exe = args.reference074 if side == "nexus_074_direct" else args.upstream
        return child([exe, model, str(STEPS)], data, args.cpu)

    return go


def validate(side, measurement, rows, expected_ids, expected_out=None, raw=None):
    r = only_result(rows)
    pass_shape = measurement["exit"] == 0
    why = None
    if not pass_shape:
        return None, dict(reason="no_success", **measurement)
    if side == "engine_a_046":
        ids = r.get("ids")
        validate_shape = (
            r.get("protocol") == "titan-qwen2-text/1"
            and r.get("backend") == "cpu"
            and r.get("generation") is True
            and r.get("finish_reason") == "length"
            and r.get("prefill") == len(expected_ids)
            and r.get("decode") == STEPS - 1
            and r.get("live_payload_bytes") == 0
        )
        evidence = {
            k: r.get(k)
            for k in ("kv_bytes", "work_bytes", "peak_payload_bytes", "prefill", "decode", "finish_reason")
        }
        raw_hex = r.get("bytes_hex")
    elif side == "nexus_074_public":
        ids = r.get("token_ids")
        ready = next((f for f in rows if f.get("event") == "ready"), {})
        observed = (
            ready.get("backend") == "CPU"
            and ready.get("reuse") is False
            and ready.get("weight_only") == "reference"
            and measurement["kv_f32_observed"]
            and r.get("reused_tokens") == 0
            and r.get("path") == "cold"
        )
        validate_shape = (
            observed
            and r.get("finish_reason") == "length"
            and r.get("input_tokens") == r.get("prompt_tokens_evaluated") == len(expected_ids)
            and r.get("generated_tokens") == STEPS
            and r.get("evaluated_decode_rows") == STEPS - 1
            and raw is not None
            and raw["public_input_ids"] == expected_ids
            and not raw["eog_ids"]
        )
        evidence = {
            k: r.get(k)
            for k in ("ttft_ms", "elapsed_ms", "decode_ms", "peak_working_bytes", "finish_reason", "path")
        }
        evidence["buffers"] = ready.get("buffers")
        raw_hex = r.get("output", "").encode("utf-8").hex()
    else:
        ids = r.get("ids")
        validate_shape = (
            r.get("backend") == "cpu"
            and r.get("kv") == "f32"
            and r.get("threads") == 1
            and r.get("mode") == "raw_fixed_length"
            and r.get("input_ids") == expected_ids
            and r.get("prefill_positions") == len(expected_ids)
            and r.get("decode_positions") == STEPS - 1
            and measurement["kv_f32_observed"]
            and not r.get("eog_ids")
        )
        evidence = {
            k: r.get(k)
            for k in (
                "requested_context",
                "context",
                "startup_ms",
                "prefill_select_ms",
                "decode_select_ms",
                "input_ids",
                "public_input_ids",
                "eog_ids",
            )
        }
        raw_hex = r.get("bytes_hex")
    if not validate_shape or not isinstance(ids, list) or len(ids) != STEPS or not isinstance(raw_hex, str):
        why = "incomparable_route_or_tokenization"
    elif expected_out is not None and (ids != expected_out["ids"] or raw_hex != expected_out["bytes_hex"]):
        why = "different_generated_ids_or_bytes"
    reply = {"ids": ids, "bytes_hex": raw_hex, **evidence}
    if why:
        return None, {"reason": why, "observed": reply, **measurement}
    return reply, evidence


def summarize(rows):
    summary = {}
    for key in ("wall_ms", "cpu_ms", "rss_peak_kib", "major_faults", "minor_faults"):
        values = [r[key] for r in rows]
        summary[key] = {"median": statistics.median(values), "min": min(values), "max": max(values)}
    final_io = [
        r["proc_io_snapshot"]["read_bytes"]
        for r in rows
        if (r["proc_io_snapshot"] or {}).get("zombie_sample")
    ]
    summary["read_bytes_final_samples"] = final_io
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    for name in ("worker", "public074", "reference074", "upstream", "python046", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("public074", "reference074", "upstream"):
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--cpu", required=True, type=int)
    parser.add_argument("--repeats", type=int, default=3, choices=range(1, 6))
    args = parser.parse_args()
    required(args.cpu in os.sched_getaffinity(0), "unavailable CPU")
    model = args.model.resolve(strict=True)
    before = model.stat()
    required(
        model.is_file() and before.st_size == MODEL_BYTES and sha(model) == MODEL_SHA, "model pin mismatch"
    )
    hashes = {}
    for name, expected in (
        ("worker", WORKER),
        ("public074", args.public074_sha256),
        ("reference074", args.reference074_sha256),
        ("upstream", args.upstream_sha256),
    ):
        p, h = acquire(getattr(args, name), expected)
        setattr(args, name, p)
        hashes[name] = h
    run = runner(args, model)
    results = {}
    runner_start = time.monotonic()
    for case, prompt in CASES.items():
        data = prompt.encode("utf-8")
        meta, rows = child([args.worker, "--qwen2-encode", model, "--special", "literal"], data, args.cpu)
        ids = only_result(rows).get("token_ids")
        required(meta["exit"] == 0 and isinstance(ids, list) and ids, f"tokenization: {case}")
        qual = {}
        m, frames = run("engine_a_046", prompt)
        cand, details = validate("engine_a_046", m, frames, ids)
        required(cand is not None, f"0.8.46 preflight: {case}: {details}")
        qualified = {"engine_a_046": cand}
        qual["engine_a_046"] = cand
        raw = None
        for side in ("nexus_074_direct", "nexus_074_public", "upstream_direct"):
            m, frames = run(side, prompt)
            r, detail = validate(side, m, frames, ids, cand, raw)
            qual[side] = r if r is not None else {"status": "NOT RUN comparable timing", **detail}
            if side == "nexus_074_direct":
                raw = r
            if r is not None:
                qualified[side] = r
        wrapper_t, wrapper_rows = child(
            [args.python046, "-I", "-B", "-c", WRAPPER, args.worker, model, WORKER, "length", "text"],
            data,
            args.cpu,
        )
        q = wrapper_rows[0] if len(wrapper_rows) == 1 else {}
        required(
            wrapper_t["exit"] == 0
            and q.get("token_ids") == cand["ids"]
            and q.get("bytes_hex") == cand["bytes_hex"]
            and q.get("worker_sha256") == WORKER
            and q.get("wheel_version") == "0.8.46",
            f"installed wrapper: {case}",
        )
        samples = {side: [] for side in qualified}
        for rep in range(args.repeats):
            order = tuple(qualified)
            for side in order if rep % 2 == 0 else order[::-1]:
                required(time.monotonic() - runner_start < 900, "whole comparison time budget reached")
                m, frames = run(side, prompt)
                checked, detail = validate(side, m, frames, ids, cand, raw)
                required(checked is not None, f"timed output/route changed: {case}/{side}: {detail}")
                samples[side].append({"pair": rep, **m})
        results[case] = {
            "literal_prefix": prompt,
            "input_ids": ids,
            "prefill_positions": len(ids),
            "decode_positions": STEPS - 1,
            "continuation_utf8": bytes.fromhex(cand["bytes_hex"]).decode("utf-8"),
            "admission": qual,
            "wrapper_text_smoke": {
                "generate_call_ms": q["generate_call_ms"],
                "ids": q["token_ids"],
                "decoded": True,
            },
            "samples": samples,
            "summary": {side: summarize(values) for side, values in samples.items()},
        }
    first = CASES["ascii"].encode("utf-8")
    eos_m, eos_rows = child(
        [
            args.worker,
            "--qwen2-decode-text",
            model,
            "--steps",
            "3",
            "--stop",
            "eos",
            "--output",
            "bytes",
            "--weight-bytes",
            str(WEIGHT),
        ],
        first,
        args.cpu,
    )
    eos = only_result(eos_rows)
    required(
        eos_m["exit"] == 0
        and eos.get("ids") == results["ascii"]["admission"]["engine_a_046"]["ids"]
        and eos.get("finish_reason") == "length",
        "real EOS mode, no EOG expected in 3 steps",
    )
    marker = {}
    for mode in ("literal", "all"):
        m, frames = child([args.worker, "--qwen2-encode", model, "--special", mode], b"<|im_end|>", args.cpu)
        marker[mode] = only_result(frames).get("token_ids")
        required(m["exit"] == 0 and marker[mode], "literal/explicit marker")
    required(
        marker["all"] == [151645] and marker["literal"] != marker["all"], "marker is not an implicit EOS"
    )
    m, frames = child(
        [args.worker, "--qwen2-decode-text", model, "--steps", "1", "--weight-bytes", str(WEIGHT - 1)],
        first,
        args.cpu,
    )
    required(
        m["exit"] == 6 and frames == [{"event": "error", "reason": "weight_limit"}],
        "training file weight quota",
    )
    after = model.stat()
    required(
        (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
        == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
        and sha(model) == MODEL_SHA,
        "model changed",
    )
    cpu_name = next(
        line.split(":", 1)[1].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )
    report = {
        "scope": "short literal Qwen2.5 smoke and matched one-shot CPU wall measurements, no chat or model-quality benchmark",
        "model": {"revision": MODEL_REF, "bytes": MODEL_BYTES, "sha256": MODEL_SHA},
        "versions": {
            "candidate": "0.8.46",
            "reference_074": BASE074,
            "upstream": UPSTREAM,
            "wheel_sha256": WHEEL,
        },
        "candidate_source": "5f30198b99c11edfbfa7778caaadb573d4f893df",
        "executable_sha256": hashes,
        "reference_harness_sha256": sha(Path(__file__).with_name("reference.cpp")),
        "runner_sha256": sha(__file__),
        "host": {
            "cpu_model": cpu_name,
            "logical_cpu": args.cpu,
            "architecture": os.uname().machine,
            "kernel": os.uname().release,
        },
        "design": {
            "trials_per_admitted_side": args.repeats,
            "steps": STEPS,
            "window_bytes": WINDOW,
            "weight_limit": WEIGHT,
            "work_limit": WORK,
            "cache": "new process per trial; model pages prewarmed by pinning and qualification, not cold",
            "timing": "process start through exit; input prepared outside interval; paired order reverses on alternate repeats",
            "rss": "per-process wait4 ru_maxrss (KiB); mmap and reserved context differ",
            "stage_latency": "reference internal counters only; S25 prefill/decode count positions, not milliseconds",
            "io": "proc read_bytes only used as final when zombie sample observed; Linux page cache and mmap affect counters",
            "vram": "N/A CPU-only; Windows/GPU not run",
        },
        "cases": results,
        "controls": {
            "text_eos_mode": {
                "ids": eos["ids"],
                "finish": eos["finish_reason"],
                "generated_eos": "not observed within limit",
            },
            "marker_tokenization": marker,
            "insufficient_weight_budget": "weight_limit",
        },
        "generation": "text continuation on exactly one pinned real model; no general quality claim",
    }
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    for case, item in results.items():
        print(
            case,
            item["continuation_utf8"],
            {k: round(v["wall_ms"]["median"], 1) for k, v in item["summary"].items()},
        )


if __name__ == "__main__":
    main()
