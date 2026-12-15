"""Preregistered B-only confirmation on pinned private and stock S25 workers."""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import json
import math
import os
import platform
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
AB_RUN = BASE / "q4_ordered" / "run.py"
SPEC = importlib.util.spec_from_file_location("ordered_ab", AB_RUN)
assert SPEC is not None and SPEC.loader is not None
ab = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ab)
ab.ENV_KEY = "NEXUS_QCPU_Q4_B_CONFIRM"
real = ab.real
SOURCE = "8d91cfe5ae001eb1a056d6689ddced5e439f6baf"
NATIVE_TREE = "c9db7cef583efb71dad8863b5171e74d53b33770"
OFFICIAL52 = "df6e6e07b7d0854ce2289e670392f4fb2688e4b3"
METRICS = ("wall_ms", "cpu_ms")

# Use a fresh, small observer for each timed process. Its own interpreter startup
# is outside the measurement. Raw logits from other children are never parsed
# into the observer before it starts a worker: the fork/exec RSS floor stays low.
LAUNCHER = r"""
import base64, hashlib, json, os, shutil, signal, subprocess, sys, tempfile, time
args=json.loads(sys.argv[1])
env={"PATH":"/usr/bin:/bin","LC_ALL":"C.UTF-8"}
if args["mode"] is not None:
    env["NEXUS_QCPU_Q4_B_CONFIRM"]=args["mode"]
taskset=shutil.which("taskset",path=env["PATH"])
assert taskset
observer_rss_kib=int(open("/proc/self/statm").read().split()[1])*os.sysconf("SC_PAGE_SIZE")//1024
assert observer_rss_kib < 30*1024, observer_rss_kib
data=sys.stdin.buffer.read(1<<20)
with tempfile.TemporaryFile() as inp, tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
    inp.write(data)
    inp.seek(0)
    start=time.perf_counter_ns()
    child=subprocess.Popen([taskset,"-c",str(args["cpu"]),*args["argv"]],env=env,
        stdin=inp,stdout=out,stderr=err,start_new_session=True)
    until=time.monotonic()+100
    timed_out=False
    while True:
        pid,status,usage=os.wait4(child.pid,os.WNOHANG)
        if pid:
            break
        if time.monotonic()>=until:
            timed_out=True
            try:
                os.killpg(child.pid,signal.SIGKILL)
            except ProcessLookupError:
                pass
            _,status,usage=os.wait4(child.pid,0)
            break
        time.sleep(0.005)
    child.returncode=os.waitstatus_to_exitcode(status)
    total=(time.perf_counter_ns()-start)/1e6
    out.seek(0)
    err.seek(0)
    stdout,stderr=out.read((1<<20)+1),err.read((1<<20)+1)
    assert len(stdout)<=1<<20 and len(stderr)<=1<<20
    print(json.dumps({"measurement":{
        "exit":child.returncode,"timeout":timed_out,
        "wall_ms":total,"cpu_ms":1000*(usage.ru_utime+usage.ru_stime),
        "rss_peak_kib":usage.ru_maxrss,"major_faults":usage.ru_majflt,
        "minor_faults":usage.ru_minflt,"stdout_sha256":hashlib.sha256(stdout).hexdigest(),
        "observer_rss_before_spawn_kib":observer_rss_kib},
        "stdout":base64.b64encode(stdout).decode(),"stderr":base64.b64encode(stderr).decode()}))
"""


def measured(argv, data, cpu, mode=None):
    argv = json.dumps({"argv": list(map(str, argv)), "cpu": cpu, "mode": mode})
    child = subprocess.run(
        [sys.executable, "-I", "-B", "-c", LAUNCHER, argv],
        input=data,
        capture_output=True,
        env=real.ENV,
        timeout=120,
        check=False,
    )
    real.required(child.returncode == 0 and not child.stderr, f"observer failed: {child.stderr[:600]!r}")
    result = json.loads(child.stdout)
    return result["measurement"], base64.b64decode(result["stdout"]), base64.b64decode(result["stderr"])


def native_call(args, model, side, ids, expected, prompt):
    exe = args.worker if side == "stock" else args.trial
    mode = "1" if side == "b" else None
    m, stdout, stderr = measured(ab.native(exe, model), prompt.encode("utf-8"), args.cpu, mode)
    row = ab.ok(m, stdout, stderr)
    qual, why = real.validate("engine_a_046", m, [row], ids, expected)
    real.required(qual is not None, f"{side}: {why}")
    real.required(
        m["rss_peak_kib"] > m["observer_rss_before_spawn_kib"],
        "worker RSS does not clear lean observer's fork floor",
    )
    return m, stdout


def hero_call(args, model, prompt, ids, expected, raw074):
    argv = [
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
    request = {
        "id": 1,
        "op": "generate",
        "prompt": prompt,
        "chat": False,
        "max_tokens": real.STEPS,
        "cache": False,
        "reuse": False,
        "stream": False,
        "timeout_ms": 90000,
    }
    m, stdout, stderr = measured(argv, (json.dumps(request) + '\n{"op":"quit"}\n').encode(), args.cpu)
    log = stderr.decode("utf-8", errors="replace")
    m["kv_f32_observed"] = "K (f32)" in log and "V (f32)" in log
    rows = [json.loads(line) for line in stdout.splitlines()]
    result, why = real.validate("nexus_074_public", m, rows, ids, expected, raw074)
    real.required(result is not None, f"Hero 0.7.4: {why}")
    return m


def drift(a, b):
    return max(a, b) / min(a, b) - 1


def pair_noise(a, b):
    return {k: drift(a[k], b[k]) for k in METRICS}


def frac(m):
    return m["cpu_ms"] / m["wall_ms"]


def check_quiet(r, limit, cpu_ratio):
    return max(r["relative"].values()) <= limit and min(r["cpu_wall_fraction"]) >= cpu_ratio


def quiet_control(args, model, ids, expected, prompt):
    a0, std0 = native_call(args, model, "stock", ids, expected, prompt)
    a1, std1 = native_call(args, model, "stock", ids, expected, prompt)
    real.required(std0 == std1, "stock/stock stdout mismatch")
    return {"runs": [a0, a1], "relative": pair_noise(a0, a1), "cpu_wall_fraction": [frac(a0), frac(a1)]}


def gate_block(after, before, timed_pairs, guard):
    limit, q = guard["metric_relative_guard"], guard["minimum_cpu_wall_fraction"]
    drift_medians = {
        k: drift(
            statistics.median(r[k] for r in before["runs"]), statistics.median(r[k] for r in after["runs"])
        )
        for k in METRICS
    }
    wall_cpu_min = min(frac(t[m]) for t in timed_pairs for m in ("stock", "b"))
    failures = []
    if not check_quiet(after, limit, q):
        failures.append("post_stock_stock")
    if max(drift_medians.values()) > limit:
        failures.append("pre_post_median_drift")
    if wall_cpu_min < q:
        failures.append("thread_deschedule_floor")
    return failures, drift_medians, wall_cpu_min


def evaluate(pairs, criterion, seed):
    n = len(pairs)
    effects = {k: [1 - p["b"][k] / p["stock"][k] for p in pairs] for k in METRICS}
    ratio = {
        k: 1 - statistics.median(p["b"][k] for p in pairs) / statistics.median(p["stock"][k] for p in pairs)
        for k in METRICS
    }
    alpha = criterion["bootstrap_family_alpha"] / criterion["bootstrap_endpoints"]
    # Independent stationary sign assumption. With n=8, the minimum is a
    # conservative distribution-free one-sided lower bound: 2**-n < alpha.
    real.required(2**-n <= alpha, "not enough pairs for the registered exact bound")
    rng = random.Random(seed)
    data = {k: [] for k in METRICS}
    for _ in range(criterion["bootstrap_draws"]):
        picks = [rng.randrange(n) for _ in range(n)]
        for k in METRICS:
            data[k].append(statistics.median(effects[k][i] for i in picks))
    lower = {
        k: {
            "bootstrap_lower": sorted(data[k])[max(0, math.floor(alpha * len(data[k])) - 1)],
            "exact_order_stat_lower": min(effects[k]),
            "positive_pairs": sum(v > 0 for v in effects[k]),
        }
        for k in METRICS
    }
    rss = [p["b"]["rss_peak_kib"] / p["stock"]["rss_peak_kib"] for p in pairs]
    qualifies = (
        ratio["wall_ms"] >= criterion["median_wall_reduction_min"]
        and ratio["cpu_ms"] >= criterion["median_cpu_reduction_min"]
        and all(r["bootstrap_lower"] > 0 and r["exact_order_stat_lower"] > 0 for r in lower.values())
        and max(rss) <= criterion["rss_pair_max_ratio"]
    )
    return {
        "pairs": n,
        "ratio_of_medians_reductions": ratio,
        "paired_reductions": effects,
        "alpha_per_metric": alpha,
        "one_sided_paired_median_lower": lower,
        "peak_rss_ratio_max": max(rss),
        "qualifies": qualifies,
    }


def check_refusals(args, model):
    failures = {}
    for name, data, reason, kwargs in (
        ("short_weight_budget", b"Hello, world!", "weight_limit", {"weight": real.WEIGHT - 1}),
        ("invalid_input_utf8", b"\xff", "invalid_utf8", {}),
        ("short_window", b"Hello, world!", "window_too_small", {"window": 17}),
    ):
        frames = []
        for exe, mode in ((args.worker, None), (args.trial, "1")):
            m, stdout, stderr = ab.process(ab.native(exe, model, **kwargs), data, args.cpu, mode=mode)
            real.required(
                m["exit"] == 6 and not stderr and json.loads(stdout) == {"event": "error", "reason": reason},
                f"{name}: error handling",
            )
            frames.append(stdout)
        real.required(frames[0] == frames[1], f"{name}: error frames differ")
        failures[name] = {"reason": reason, "identical_stdout": True, "exit": 6}
    m, stdout, stderr = ab.process(ab.native(args.trial, model), b"Hello, world!", args.cpu, mode="unknown")
    real.required(
        m["exit"] == 6
        and not stderr
        and json.loads(stdout) == {"event": "error", "reason": "invalid_method"},
        "unknown selector did not reject explicitly",
    )
    return failures


def preserve_progress(path, result):
    path = path.with_suffix(".partial.json")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "worker", "trial", "public074", "raw074", "unit", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for pin_name in ("trial", "unit", "prereg"):
        parser.add_argument(f"--{pin_name}-sha256", required=True)
    args = parser.parse_args()
    prereg = HERE / "preregistration.json"
    real.required(real.sha(prereg) == args.prereg_sha256, "registration SHA mismatch")
    plan = json.loads(prereg.read_text(encoding="utf-8"))
    real.required(
        plan["frozen_before_e2e"]
        and plan["base"] == SOURCE
        and plan["cases"] == list(real.CASES)
        and plan["pairs_per_case"] == 8,
        "preregistered case/count",
    )
    args.cpu = plan["cpu"]
    real.required(args.cpu in os.sched_getaffinity(0), "unavailable preregistered CPU")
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
        ("public074", ab.PUBLIC),
        ("raw074", ab.RAW074),
        ("unit", args.unit_sha256),
    ):
        path, digest = real.acquire(getattr(args, name), pin)
        setattr(args, name, path)
        pins[name] = digest
    real.required(args.trial != args.worker and pins["trial"] != pins["worker"], "not a separate worker")
    published_path = BASE / "result-046-cpu.json"
    old = json.loads(published_path.read_text(encoding="utf-8"))
    real.required(
        old["model"]["sha256"] == real.MODEL_SHA
        and old["executable_sha256"]["public074"] == ab.PUBLIC
        and old["executable_sha256"]["reference074"] == ab.RAW074
        and old["executable_sha256"]["worker"] == real.WORKER,
        "prequalification provenance",
    )

    unit, unit_out, unit_err = ab.process([args.unit], b"", args.cpu)
    real.required(unit["exit"] == 0 and not unit_err, f"B synthetic tests: {unit_err[:500]!r}")
    synthetic = json.loads(unit_out)
    real.required(
        synthetic["scale_words_compared"] == 4_063_232
        and synthetic["nonfinite_scale_refusals"] == 4_096
        and synthetic["matvec_words_compared"] == 704
        and synthetic["callback_scenarios"] == 9
        and synthetic["other_error_checks"] == 14,
        "unexpected synthetic coverage",
    )
    failures = check_refusals(args, model)
    out = {}
    # Prequalify all three prompts before any performance block is admitted.
    for case, prompt in real.CASES.items():
        prev = old["cases"][case]
        expected = prev["admission"]["engine_a_046"]
        ids = prev["input_ids"]
        meta, rows = real.child(
            [args.worker, "--qwen2-encode", model, "--special", "literal"], prompt.encode("utf-8"), args.cpu
        )
        real.required(
            meta["exit"] == 0 and real.only_result(rows)["token_ids"] == ids, f"{case} stock tokens"
        )
        raw = ab.check_raw(args, model, case, ids, expected, prompt)
        off_check = None
        if case == "ascii":
            m, frame, err = ab.process(ab.native(args.trial, model), prompt.encode("utf-8"), args.cpu)
            baseline, stock, baseline_err = ab.process(
                ab.native(args.worker, model), prompt.encode("utf-8"), args.cpu
            )
            ab.ok(m, frame, err)
            ab.ok(baseline, stock, baseline_err)
            real.required(frame == stock, "unset candidate is not the reference")
            off_check = True
        out[case] = {
            "prompt": prompt,
            "raw": raw,
            "input_ids": ids,
            "attempts": [],
            "unset_reference_equal": off_check,
            "accepted_attempt": None,
            "statistics": None,
        }
        print(f"{case} preflight raw/stock/B/Hero + negative controls PASS", file=sys.stderr, flush=True)
    preserve_progress(args.out, out)

    for idx, (case, prompt) in enumerate(real.CASES.items()):
        prev = old["cases"][case]
        raw074 = prev["admission"]["nexus_074_direct"]
        expected = prev["admission"]["engine_a_046"]
        ids = prev["input_ids"]
        control = plan["quiet"]
        order = [("stock", "b"), ("b", "stock")] * 4
        random.Random(plan["order_seed"] + idx).shuffle(order)
        for attempt in range(control["max_attempts_per_case"]):
            if attempt:
                time.sleep(control["seconds_pause_between_attempts"])
            pre = quiet_control(args, model, ids, expected, prompt)
            rec = {"attempt": attempt + 1, "before": pre, "pairs": [], "after": None}
            out[case]["attempts"].append(rec)
            if not check_quiet(pre, control["metric_relative_guard"], control["minimum_cpu_wall_fraction"]):
                rec["reject"] = ["pre_stock_stock"]
                print(
                    f"{case} attempt {attempt + 1}: quiet pre rejected {pre['relative']}",
                    file=sys.stderr,
                    flush=True,
                )
                preserve_progress(args.out, out)
                continue
            print(
                f"{case} attempt {attempt + 1}: pre qualified {pre['relative']}", file=sys.stderr, flush=True
            )
            for i, sequence in enumerate(order):
                m, frames = {}, {}
                for side in sequence:
                    m[side], frames[side] = native_call(args, model, side, ids, expected, prompt)
                real.required(frames["stock"] == frames["b"], f"{case}/{i + 1}: different native full stdout")
                rec["pairs"].append({"order": sequence, "identical_stdout": True, **m})
                print(
                    f"{case} {attempt + 1}.{i + 1}: "
                    + " ".join(f"{side}={v['wall_ms']:.1f}ms/{v['cpu_ms']:.1f}cpu" for side, v in m.items()),
                    file=sys.stderr,
                    flush=True,
                )
            post = quiet_control(args, model, ids, expected, prompt)
            rec["after"] = post
            failed, median_drift, cpu_wall_min = gate_block(post, pre, rec["pairs"], control)
            rec["reject"] = failed
            rec["pre_post_median_drift"] = median_drift
            rec["min_pair_cpu_wall_fraction"] = cpu_wall_min
            print(
                f"{case} attempt {attempt + 1}: post {failed or 'qualified'}; drift {median_drift}",
                file=sys.stderr,
                flush=True,
            )
            preserve_progress(args.out, out)
            if not failed:
                out[case]["accepted_attempt"] = attempt + 1
                break
        out[case]["hero_public"] = [
            hero_call(args, model, prompt, ids, expected, raw074)
            for _ in range(plan["hero_public_repeats_per_case"])
        ]
        preserve_progress(args.out, out)

    for idx, case in enumerate(real.CASES):
        rec = out[case]
        if rec["accepted_attempt"] is None:
            continue
        selected = rec["attempts"][rec["accepted_attempt"] - 1]["pairs"]
        rec["statistics"] = evaluate(selected, plan["primary"], plan["primary"]["bootstrap_seed"] + idx)

    after = model.stat()
    real.required(
        (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
        == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
        and real.sha(model) == real.MODEL_SHA,
        "model changed",
    )
    for name, pin in pins.items():
        real.required(real.sha(getattr(args, name)) == pin, "executable changed")
    real.required(real.sha(prereg) == args.prereg_sha256, "registration changed")
    host = next(
        line.partition(":")[2].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )
    qualifies = all(c["statistics"] is not None and c["statistics"]["qualifies"] for c in out.values())
    report = {
        "scope": "confirmatory B-only private proof; no release or approval by itself",
        "source": SOURCE,
        "native_tree_before_probe": NATIVE_TREE,
        "official_052_static_only": OFFICIAL52,
        "public_hero074_source": real.BASE074,
        "candidate_version": "0.8.46",
        "executable_sha256": pins,
        "inputs_sha256": {
            "confirm_patch": real.sha(HERE / "confirm.patch"),
            "runner": real.sha(HERE / "run.py"),
            "prior_runner_helpers": real.sha(AB_RUN),
            "qualification_report": real.sha(published_path),
            "preregistration": args.prereg_sha256,
            "lean_observer_code": hashlib.sha256(LAUNCHER.encode()).hexdigest(),
        },
        "model": {"sha256": real.MODEL_SHA, "size_bytes": real.MODEL_BYTES, "revision": real.MODEL_REF},
        "host": {
            "cpu_model": host,
            "cpu": args.cpu,
            "kernel": platform.release(),
            "architecture": platform.machine(),
        },
        "design": {
            "preregistered_plan": plan,
            "case_e2e_p95": plan["p95"],
            "full_052_performance": "NOT RUN: source distinction only",
            "threads": 1,
            "steps": real.STEPS,
            "stop": "length",
            "output": "bytes",
            "kv": "F32",
            "window_bytes": real.WINDOW,
            "work_bytes": real.WORK,
            "weight_bytes": real.WEIGHT,
            "wall": "spawn through wait4, warmed file pages, one-shot, not TTFT",
            "rss": "wait4 peak worker RSS via fresh lean observer; raw logit process not used for timed RSS",
            "physical_io": "NOT RUN",
            "quality": "exact F32 logits and IDs/bytes on the small corpus; no general quality claim",
        },
        "qualifies_for_next_review": qualifies,
        "synthetic": synthetic,
        "cases": out,
        "error_parity": failures,
        "invalid_trial_selector": "invalid_method",
    }
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
