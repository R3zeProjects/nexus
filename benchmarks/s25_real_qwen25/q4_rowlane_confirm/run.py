"""Independent near-adjacent exact Q4_0 micro; stock-only CPU admission, no inference."""
from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import math
import os
import platform
import statistics
import subprocess
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.with_name("q4_rowlane")
BASE = "b2f1c492f3b5947a7094555adb1761efee6334cc"
NATIVE = "c9db7cef583efb71dad8863b5171e74d53b33770"
PUBLISHED = "a7938e15dcbeca9b7dcb1fe0263c1198e7f1e4e1"
OLD_RUN = "57826e44774d8ab3b27552a24a43b2b8b157632fd5b58d7abd12500efb8c1b36"
BIN_OLD = "d1666472216986a2fd023c1e898b1f4c4a6152cf0f56e4db33183ca540e51ddf"
OBJECT = "8e135ce6576b504d33776d0f589834d369d6467dd3ea01c8dfc8d52e3b409bc3"
SHAPES = (
    ("blk.0.attn_q.weight", 896, 896, 896, 1),
    ("blk.0.attn_k.weight", 896, 128, 128, 1),
    ("blk.0.ffn_gate.weight", 896, 4864, 4860, 3),
    ("blk.0.ffn_down.weight", 4864, 896, 888, 3),
)
CPU_ORDER = (6, 3, 1, 4)
TIMED_EVENTS = (
    "before", "before", *(("AB",) * 4 + ("between",)) * 3, *(("AB",) * 4), "after", "after"
)
ENV = {"PATH": "/usr/bin:/bin", "LC_ALL": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1"}

spec = importlib.util.spec_from_file_location("rowlane_previous_runner", OLD / "run.py")
assert spec and spec.loader
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
required, sha, rel = prior.required, prior.sha, prior.rel


def utc():
    return datetime.now(timezone.utc).isoformat()


def verify_plan(plan):
    required(
        plan["frozen_before_timing"]
        and plan["base"] == BASE
        and plan["previous_result"] == PUBLISHED
        and plan["native_tree"] == NATIVE
        and plan["candidate_object_sha256"] == OBJECT
        and plan["previous_qa_binary_sha256"] == BIN_OLD
        and tuple(plan["cpu_screen_order"]) == CPU_ORDER
        and tuple(plan["shapes"]) == tuple(s[0] for s in SHAPES)
        and plan["calls_per_side"] == 8
        and plan["pairs_per_shape"] == 16
        and plan["groups_per_shape"] == 4,
        "preregistration shape/identity",
    )


def metrics(pair, expected_count):
    result = {}
    for side in ("a", "b"):
        calls = pair[side]
        required(
            len(calls) == expected_count
            and all(
                len(c) == 2 and all(not isinstance(x, bool) and math.isfinite(x) and x > 0 for x in c)
                for c in calls
            ),
            "invalid call count/metric",
        )
        result[side] = {
            "wall_ms": statistics.mean(c[0] for c in calls),
            "cpu_ms": statistics.mean(c[1] for c in calls),
        }
    return result


def noise(samples, spec, screen=False):
    aa, fractions, raw_fractions, before, after = [], [], [], [], []
    for row, means in samples:
        role = row["role"]
        ac, bc = means["a"]["cpu_ms"], means["b"]["cpu_ms"]
        if role != "AB":
            aa.append({"where": role, "relative_cpu": rel(ac, bc)})
            if role == "before":
                before.extend((ac, bc))
            if role == "after":
                after.extend((ac, bc))
        fractions.extend(means[s]["cpu_ms"] / means[s]["wall_ms"] for s in ("a", "b"))
        raw_fractions.extend(c / w for s in ("a", "b") for w, c in row[s])
    drift = None if screen else rel(statistics.median(before), statistics.median(after))
    limit = spec["max_relative_aa_and_pre_post_drift"]
    fail = [f'{p["where"]} A/A #{i + 1}' for i, p in enumerate(aa) if p["relative_cpu"] > limit]
    if drift is not None and drift > limit:
        fail.append("pre/post A/A median drift")
    if min(fractions) < spec["minimum_cpu_wall_fraction"]:
        fail.append("aggregate CPU/wall")
    return {
        "aa": aa,
        "cpu_pre_post_drift": drift,
        "min_aggregate_cpu_wall": min(fractions),
        "min_call_cpu_wall_diagnostic": min(raw_fractions),
        "failures": fail,
        "qualified": not fail,
    }


def lower_block(effects, plan):
    # Enumerate (not sample) all whole chronological-group draws.
    groups = [effects[n : n + 4] for n in range(0, len(effects), 4)]
    required(len(groups) == 4, "block-resampling count")
    pooled = sorted(statistics.median(itertools.chain.from_iterable(g)) for g in itertools.product(groups, repeat=4))
    return pooled[math.floor(plan["alpha"] * len(pooled)) - 1]


def scheduler(row, cpu):
    a, b = row["before"], row["after"]
    required(a["cpu"] == b["cpu"] == cpu, "CPU affinity mismatch")
    d = {k: b[k] - a[k] for k in ("minor_faults", "major_faults", "voluntary_cs", "involuntary_cs")}
    required(min(d.values()) >= 0, "backwards process counters")
    ta, tb = a["cpu_ticks"], b["cpu_ticks"]
    st, sp = a["thread_schedstat"], b["thread_schedstat"]
    d["cpu_steal_ticks"] = tb[7] - ta[7] if ta is not None and tb is not None and tb[7] >= ta[7] else None
    d["thread_schedstat_delta"] = (
        [v - u for u, v in zip(st, sp, strict=True)]
        if st is not None and sp is not None and all(u <= v for u, v in zip(st, sp, strict=True))
        else None
    )
    d["shared_peak_rss_kib"] = b["shared_peak_rss_kib"]
    return d


def summarize(row, shape, index, cpu, plan, screen=False):
    name, cols, rows, lanes, requests = shape
    required(
        row["event"] == ("screen" if screen else "confirm")
        and row["tensor"] == name
        and (row["columns"], row["rows"], row["verified_words_per_call"]) == (cols, rows, rows)
        and 0 < row["store_held_peak"] <= row["store_limit"] == (1 << 20),
        "wrong tensor or Store",
    )
    required(
        (row["simd_rows"], row["window_requests"], row["packed_scratch_high"]) == (0, 0, 0)
        if screen
        else (row["simd_rows"], row["window_requests"]) == (lanes, requests)
        and 0 < row["packed_scratch_high"] <= 128
        and row["simd_rows"] * cols // 32 + row["scalar_blocks"] == rows * cols // 32,
        "trial/store admission",
    )
    pairs = row["pairs"]
    expected = ("screen",) if screen else TIMED_EVENTS
    required(tuple(p["role"] for p in pairs) == expected, "wrong chronological pair order")
    required(all(p["first"] in {"AB", "BA"} for p in pairs), "call order")
    samples = [(p, metrics(p, plan["calls_per_side"])) for p in pairs]
    ctrl = noise(samples, plan["noise"], screen)
    out = {"tensor": name, "noise": ctrl, "scheduler": scheduler(row, cpu), "qualifies": ctrl["qualified"]}
    if screen:
        return out
    ab = [(p, m) for p, m in samples if p["role"] == "AB"]
    required(
        all(sum(p["first"] == "AB" for p, _ in ab[i : i + 4]) == 2 for i in range(0, len(ab), 4)),
        "within-group call order not balanced",
    )
    vals = [m for _, m in ab]
    med_cpu = {s: statistics.median(m[s]["cpu_ms"] for m in vals) for s in ("a", "b")}
    med_wall = {s: statistics.median(m[s]["wall_ms"] for m in vals) for s in ("a", "b")}
    effects = [1 - m["b"]["cpu_ms"] / m["a"]["cpu_ms"] for m in vals]
    reduction = 1 - med_cpu["b"] / med_cpu["a"]
    bounds = None
    gate = plan["gate"]
    failures = []
    if ctrl["qualified"]:
        bounds = prior.lower_bounds(effects, gate, index)
        bounds["block_resampling_lower"] = lower_block(effects, gate)
        if ".ffn_" in name:
            if reduction < gate["ffn_thread_cpu_median_reduction_min"]:
                failures.append("FFN median-CPU reduction")
            for key in ("bootstrap_lower", "exact_order_stat_lower", "block_resampling_lower"):
                if bounds[key] <= 0:
                    failures.append(key)
        elif reduction < -gate["attn_thread_cpu_median_regression_max"]:
            failures.append("attn median-CPU regression")
    out.update(
        median_thread_cpu_ms=med_cpu,
        median_wall_ms=med_wall,
        max_observed_thread_cpu_sample_ms={s: max(m[s]["cpu_ms"] for m in vals) for s in ("a", "b")},
        max_observed_wall_sample_ms={s: max(m[s]["wall_ms"] for m in vals) for s in ("a", "b")},
        thread_cpu_reduction=reduction,
        paired_count=len(effects),
        paired_cpu_favorable=sum(e > 0 for e in effects),
        paired_wall_favorable=sum(m["a"]["wall_ms"] > m["b"]["wall_ms"] for m in vals),
        paired_lower_if_noise_admitted=bounds,
        effect_gate_failures=failures,
        qualifies=ctrl["qualified"] and not failures,
    )
    return out


def invoke(exe, cpu, option, model=None):
    cmd = ["/usr/bin/taskset", "-c", str(cpu), str(exe), option]
    if model is not None:
        cmd.append(str(model))
    d = {"started_utc": utc(), "ended_utc": None, "rows": []}
    try:
        process = subprocess.run(cmd, env=ENV, capture_output=True, text=True, timeout=100, check=False)
        d.update(returncode=process.returncode, stderr=process.stderr)
        stdout = process.stdout
    except subprocess.TimeoutExpired as e:
        d.update(returncode=None, stderr="timeout")
        stdout = (e.stdout or b"").decode("utf-8", errors="backslashreplace")
    d["ended_utc"] = utc()
    for line in stdout.splitlines():
        try:
            d["rows"].append(json.loads(line))
        except json.JSONDecodeError:
            d.setdefault("invalid_lines", []).append(line)
    return d


def subprocess_ok(raw, count):
    required(
        raw["returncode"] == 0 and not raw["stderr"] and len(raw["rows"]) == count and "invalid_lines" not in raw,
        "invalid/failed subprocess, raw retained",
    )


def file_state(path):
    stat = path.stat()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)


def verify_real_qa(raw):
    subprocess_ok(raw, 5)
    prior.verify_qa(raw["rows"][0])
    for (name, cols, rows, lanes, requests), r in zip(SHAPES, raw["rows"][1:], strict=True):
        required(
            r["event"] == "ready" and r["tensor"] == name
            and (r["columns"], r["rows"], r["simd_rows"], r["window_requests"]) == (cols, rows, lanes, requests)
            and 0 < r["packed_scratch_high"] <= 128,
            "original exact kernel QA",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "confirm", "old-build", "stock-worker", "stock-build", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--confirm-sha256", required=True)
    parser.add_argument("--prereg-sha256", required=True)
    parser.add_argument("--run-confirm", action="store_true", required=True)
    args = parser.parse_args()
    plan_path = HERE / "preregistration.json"
    required(sha(plan_path) == args.prereg_sha256 and sha(OLD / "run.py") == OLD_RUN, "prereg/compat pin")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    verify_plan(plan)

    confirm, model = args.confirm.resolve(strict=True), args.model.resolve(strict=True)
    worker = args.stock_worker.resolve(strict=True)
    verify = args.old_build.resolve(strict=True) / "nexus-s25-q4-rowlane-micro"
    obj = verify.with_name("rowlane.o")
    stock = args.stock_build.resolve(strict=True)
    state = file_state(model)
    required(model.is_file() and state[2] == prior.MODEL_BYTES and sha(model) == prior.MODEL_SHA, "model pin")
    required(
        sha(worker) == prior.WORKER and sha(stock / "nexus-titan") == prior.WORKER
        and sha(confirm) == args.confirm_sha256 and sha(verify) == BIN_OLD and sha(obj) == OBJECT,
        "executable/stock pin",
    )
    allowed = sorted(os.sched_getaffinity(0))
    report = {
        "schema": 1, "task": plan["task"], "base": BASE, "native_tree": NATIVE, "previous": PUBLISHED,
        "started_utc": utc(), "ended_utc": None, "verdict": "IN PROGRESS", "selected_cpu": None,
        "model": {"sha256": prior.MODEL_SHA, "revision": prior.MODEL_REV, "bytes": prior.MODEL_BYTES},
        "sha256": {
            "preregistration": args.prereg_sha256, "confirm": args.confirm_sha256,
            "previous_rowlane_object": OBJECT, "exact_qa": BIN_OLD, "stock_worker": prior.WORKER,
            "stock_archives": {a: sha(stock / a) for a in prior.ARCHIVES},
        },
        "host": {
            "platform": platform.platform(), "allowed_cpus": allowed, "clock_ticks": os.sysconf("SC_CLK_TCK"),
            "model_name": next(
                (l.partition(":")[2].strip() for l in Path("/proc/cpuinfo").read_text().splitlines()
                 if l.startswith("model name")),
                "unavailable",
            ),
        },
        "cpu_screens": [], "preflight_not_timed": None, "confirm": None, "reason": None,
        "b_runtime_change": False, "hero_comparison": "NOT RUN: no comparable row kernel timing in public Hero",
        "end_to_end": "NOT RUN: no inference CLI, quality, physical disk I/O, or real availability",
        "p95": "NOT RUN: 16 samples do not establish p95 or SLA",
    }
    out = args.out.resolve()
    # Reserve once; a repeated invocation may not overwrite earlier evidence.
    with out.open("x", encoding="utf-8") as f:
        f.write(json.dumps(report) + "\n")

    def save():
        tmp = out.with_name(out.name + ".checkpoint")
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(out)

    try:
        for cpu in CPU_ORDER:
            entry = {"cpu": cpu, "available": cpu in allowed}
            report["cpu_screens"].append(entry)
            if not entry["available"]:
                continue
            raw = entry["raw"] = invoke(confirm, cpu, "--screen", model)
            save()
            subprocess_ok(raw, 4)
            entry["summary"] = [
                summarize(r, shp, i, cpu, plan, screen=True)
                for i, (r, shp) in enumerate(zip(raw["rows"], SHAPES, strict=True))
            ]
            if all(s["qualifies"] for s in entry["summary"]):
                report["selected_cpu"] = cpu
                break
        if report["selected_cpu"] is None:
            report["verdict"], report["reason"] = "NOT RUN", "No CPU passed the fixed stock-only A/A screen"
        else:
            cpu = report["selected_cpu"]
            report["preflight_not_timed"] = invoke(verify, cpu, "--verify-real", model)
            verify_real_qa(report["preflight_not_timed"])
            raw = invoke(confirm, cpu, "--confirm", model)
            report["confirm"] = {"raw": raw}
            save()
            subprocess_ok(raw, 4)
            summaries = [
                summarize(r, shp, i, cpu, plan)
                for i, (r, shp) in enumerate(zip(raw["rows"], SHAPES, strict=True))
            ]
            report["confirm"]["summary"] = summaries
            if any(not s["noise"]["qualified"] for s in summaries):
                report["verdict"], report["reason"] = "NOT QUALIFIED", "Final A/A or CPU/wall guard failed"
            elif not all(s["qualifies"] for s in summaries):
                report["verdict"], report["reason"] = "NOT QUALIFIED", "Preregistered shape-effect gate failed"
            else:
                report["verdict"], report["reason"] = "MICRO QUALIFIED", "Only the four matched row shapes"
    except (ValueError, KeyError, TypeError, OSError) as exc:
        report["verdict"], report["reason"] = "INVALID", str(exc)

    report["model_unchanged"] = file_state(model) == state and sha(model) == prior.MODEL_SHA
    if not report["model_unchanged"]:
        report["verdict"], report["reason"] = "INVALID", "Model changed during trial"
    report["ended_utc"] = utc()
    save()
    print(report["verdict"], report["reason"])
    if report["verdict"] == "INVALID":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
