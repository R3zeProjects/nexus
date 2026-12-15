"""One within-process Q4_0 row-lane micro series; no inference or E2E timing."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import statistics
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = "5fc907fc9da433ec87458167c593959c8e2b90ea"
NATIVE = "c9db7cef583efb71dad8863b5171e74d53b33770"
WORKER = "09677820772729dc5226a333efa18c7066cdc2baf2e651a572deb67b9fcbe971"
MODEL_SHA = "7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed"
MODEL_REV = "9217f5db79a29953eb74d5343926648285ec7e67"
MODEL_BYTES = 428_730_208
CPU = 4
ARCHIVES = (
    "libtitan_numeric.a",
    "libtitan_weights.a",
    "libtitan_catalog.a",
    "libnext_source.a",
    "libnext_execution.a",
    "libnext_manifest.a",
    "libnext_routing.a",
    "libnext_ledger.a",
    "libnext_scalar.a",
)


def required(ok, what):
    if not ok:
        raise ValueError(what)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def cpu_wall(m):
    return m["cpu_ms"] / m["wall_ms"]


def metric_ok(m):
    required(
        set(m) == {"cpu_ms", "wall_ms"}
        and all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in m.values()),
        "timing shape",
    )


def pair_ok(pair):
    required(pair["order"] in {"AB", "BA"}, "unexpected pair order")
    for mode in ("a", "b"):
        metric_ok(pair[mode])


def med(rows, mode, metric):
    return statistics.median(r[mode][metric] for r in rows)


def rel(a, b):
    return max(a, b) / min(a, b) - 1


def noise(before, after, pairs, spec):
    aa_before = [rel(r["a"]["cpu_ms"], r["b"]["cpu_ms"]) for r in before]
    aa_after = [rel(r["a"]["cpu_ms"], r["b"]["cpu_ms"]) for r in after]
    drift = rel(
        statistics.median(x[m]["cpu_ms"] for x in before for m in ("a", "b")),
        statistics.median(x[m]["cpu_ms"] for x in after for m in ("a", "b")),
    )
    min_fraction = min(cpu_wall(r[m]) for r in [*before, *pairs, *after] for m in ("a", "b"))
    limit = spec["max_relative_aa_and_pre_post_drift"]
    return {
        "a_a_before": aa_before,
        "a_a_after": aa_after,
        "a_a_pre_post_median_drift": drift,
        "minimum_thread_cpu_over_wall": min_fraction,
        "qualified": max([*aa_before, *aa_after, drift]) <= limit
        and min_fraction >= spec["minimum_cpu_wall_fraction"],
    }


def lower_bounds(effects, plan, index):
    count = len(effects)
    alpha = plan["alpha"]
    draws = plan["bootstrap_draws"]
    rng = random.Random(plan["bootstrap_seed"] + index)
    sampled = sorted(
        statistics.median(effects[rng.randrange(count)] for _ in range(count)) for _ in range(draws)
    )
    order = max(
        k for k in range(1, count + 1) if sum(math.comb(count, i) for i in range(k)) / 2**count <= alpha
    )
    return {
        "bootstrap_lower": sampled[max(0, math.floor(alpha * draws) - 1)],
        "exact_order_stat_lower": sorted(effects)[order - 1],
        "exact_rank_one_based": order,
        "exact_noncoverage_bound": sum(math.comb(count, i) for i in range(order)) / 2**count,
        "paired_positive": sum(e > 0 for e in effects),
    }


def summarize(r, expected, plan, index):
    required(r["event"] == "shape" and r["tensor"] == expected, "shape identity")
    required(
        r["expected_row_words"] == r["rows"]
        and r["simd_rows"] > 0
        and r["packed_scratch_high"] <= 128
        and r["window_requests"] > 0,
        "row/storage admission",
    )
    before, after, pairs, scalar = (r[k] for k in ("aa_before", "aa_after", "paired", "private_scalar"))
    required(
        len(before) == plan["noise"]["aa_pairs_before"] and len(after) == plan["noise"]["aa_pairs_after"],
        "A/A count",
    )
    required(len(pairs) == plan["pairs_per_shape"] and len(scalar) == 4, "main pair count")
    for p in [*before, *pairs, *after]:
        pair_ok(p)
    for m in scalar:
        metric_ok(m)
    required(sum(p["order"] == "AB" for p in pairs) == len(pairs) // 2, "order is not balanced")
    control = noise(before, after, pairs, plan["noise"])
    effects = [1 - p["b"]["cpu_ms"] / p["a"]["cpu_ms"] for p in pairs]
    bounds = lower_bounds(effects, plan["gate"], index) if control["qualified"] else None
    wall = {m: med(pairs, m, "wall_ms") for m in ("a", "b")}
    cpu = {m: med(pairs, m, "cpu_ms") for m in ("a", "b")}
    reduction = 1 - cpu["b"] / cpu["a"]
    if ".ffn_" in r["tensor"]:
        shape_qualified = (
            control["qualified"]
            and reduction >= plan["gate"]["ffn_thread_cpu_median_reduction_min"]
            and bounds is not None
            and bounds["bootstrap_lower"] > 0
            and bounds["exact_order_stat_lower"] > 0
        )
    else:
        shape_qualified = (
            control["qualified"] and reduction >= -plan["gate"]["attn_thread_cpu_median_regression_max"]
        )
    wall["private_scalar"] = statistics.median(x["wall_ms"] for x in scalar)
    cpu["private_scalar"] = statistics.median(x["cpu_ms"] for x in scalar)
    return {
        "tensor": r["tensor"],
        "median_wall_ms": wall,
        "median_thread_cpu_ms": cpu,
        "thread_cpu_reduction": reduction,
        "paired_thread_cpu_reductions": effects,
        "paired_lower_if_admitted": bounds,
        "noise": control,
        "qualifies": shape_qualified,
    }


def invoke(exe, cpu, option, model):
    return subprocess.run(
        ["/usr/bin/taskset", "-c", str(cpu), str(exe), option, str(model)],
        env={"PATH": "/usr/bin:/bin", "LC_ALL": "C.UTF-8"},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def verify_qa(qa):
    required(
        qa["event"] == "functional"
        and qa["exact_words"] == 448
        and qa["vector_rows_synthetic"] > 0
        and qa["scalar_blocks_synthetic"] > 0
        and qa["replayed_tiles"] > 0
        and qa["store_trace_pairs"] == 48
        and qa["callback_checks"] == 9
        and qa["other_errors"] == 14
        and qa["packed_tile_bytes"] == 80
        and qa["sse2_available"],
        "synthetic QA requirements",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "micro", "stock-worker", "stock-build", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--micro-sha256", required=True)
    parser.add_argument("--prereg-sha256", required=True)
    parser.add_argument("--run-micro", action="store_true", required=True)
    args = parser.parse_args()
    required(CPU in os.sched_getaffinity(0), "pinned core unavailable")
    prereg = HERE / "preregistration.json"
    required(sha(prereg) == args.prereg_sha256, "registration SHA mismatch")
    plan = json.loads(prereg.read_text(encoding="utf-8"))
    required(
        plan["frozen_before_timing"]
        and plan["base"] == BASE
        and plan["native_tree"] == NATIVE
        and plan["pairs_per_shape"] == 16
        and plan["calls_per_sample"] == 4,
        "registration scope",
    )
    model = args.model.resolve(strict=True)
    before = model.stat()
    required(
        model.is_file() and before.st_size == MODEL_BYTES and sha(model) == MODEL_SHA, "model pin mismatch"
    )
    micro = args.micro.resolve(strict=True)
    worker = args.stock_worker.resolve(strict=True)
    archive_dir = args.stock_build.resolve(strict=True)
    required(
        sha(micro) == args.micro_sha256
        and sha(worker) == WORKER
        and sha(archive_dir / "nexus-titan") == WORKER,
        "executable/stock build pin",
    )
    libs = {a: sha(archive_dir / a) for a in ARCHIVES}

    # Untimed QA on the same real shapes before any admission to timing.
    pre = invoke(micro, CPU, "--verify-real", model)
    required(pre.returncode == 0 and not pre.stderr, f"preflight failed: {pre.stderr[:1000]}")
    qa = [json.loads(row) for row in pre.stdout.splitlines()]
    required(len(qa) == 5, "preflight shape count")
    verify_qa(qa[0])
    for name, row in zip(plan["shapes"], qa[1:], strict=True):
        required(
            row["event"] == "ready"
            and row["tensor"] == name
            and row["simd_rows"] > 0
            and row["packed_scratch_high"] <= 128
            and row["window_requests"] > 0,
            "real preflight",
        )
    print("preflight: all four shapes + exact synthetic/output/storage/error guards", flush=True)

    result = invoke(micro, CPU, "--run-micro", model)
    required(result.returncode == 0 and not result.stderr, f"timed micro failed: {result.stderr[:1000]}")
    timed = [json.loads(row) for row in result.stdout.splitlines()]
    required(len(timed) == 5 and timed[0] == qa[0], "timed functional QA changed")
    by_shape = []
    for i, (name, admitted, row) in enumerate(zip(plan["shapes"], qa[1:], timed[1:], strict=True)):
        for k in ("columns", "rows", "simd_rows", "window_requests", "packed_scratch_high"):
            required(admitted[k] == row[k], "real shape changed after admission")
        by_shape.append(summarize(row, name, plan, i))

    after = model.stat()
    required(
        (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
        == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
        and sha(model) == MODEL_SHA,
        "model changed",
    )
    required(
        sha(micro) == args.micro_sha256 and sha(worker) == WORKER and sha(prereg) == args.prereg_sha256,
        "pin changed",
    )
    required(all(sha(archive_dir / a) == h for a, h in libs.items()), "stock libraries changed")
    host = next(
        line.partition(":")[2].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )
    report = {
        "scope": "standalone exact Q4_0 within-process micro, not inference/E2E or runtime",
        "source": BASE,
        "native_tree": NATIVE,
        "stock_worker_sha256": WORKER,
        "micro_sha256": args.micro_sha256,
        "stock_archives_sha256": libs,
        "inputs_sha256": {
            p: sha(HERE / p)
            for p in ("build.sh", "rowlane.cpp", "rowlane.hpp", "micro.cpp", "run.py", "preregistration.json")
        },
        "model": {"sha256": MODEL_SHA, "bytes": MODEL_BYTES, "revision": MODEL_REV},
        "host": {
            "cpu_model": host,
            "cpu": CPU,
            "kernel": platform.release(),
            "architecture": platform.machine(),
        },
        "design": {
            "prereg": plan,
            "a": "original stock library numeric::matvec",
            "b": "private 4-row SSE2 lanes over the same Store spans",
            "s": "private scalar executor diagnostic, not primary baseline",
            "wall_and_thread_cpu": "native matrix call only; each sample is 4 calls averaged",
            "store": "same opened file and one 1 MiB window; warmed pages",
            "rss_per_shape": "NOT RUN: shared process and Store",
            "e2e": "NOT RUN: separate scope if warranted",
            "hero074_performance": "NOT RUN: not a matched Q4 matrix in Hero",
            "p95": plan["p95"],
        },
        "qualifies_for_next_review": all(s["qualifies"] for s in by_shape),
        "qualification": qa,
        "summaries": by_shape,
        "observations": timed[1:],
    }
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "qualifies_for_next_review": report["qualifies_for_next_review"],
                "shapes": [
                    {
                        "tensor": r["tensor"],
                        "cpu_reduction": r["thread_cpu_reduction"],
                        "quiet": r["noise"]["qualified"],
                        "qualified": r["qualifies"],
                    }
                    for r in by_shape
                ],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
