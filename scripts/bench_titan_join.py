"""Matched Linux CPU timings for the installed opt-in joining layer, not a model benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import runpy
import statistics
import sys
import tempfile
import time
from pathlib import Path

import nexus_simple
from nexus_simple.joined_engine import JoinedEngine
from nexus_simple.standalone import TitanSession

ROOT = Path(__file__).resolve().parents[1]
MODEL = "fd93753d65f3ed8e3904c4dbd221e24db1fb5175b1dad1dc88ce65b315e66a00"
QUALITY = ("AAA", (260, 260, 260), "length")


def _host(cpu):
    with open("/proc/stat", encoding="ascii") as stream:
        for line in stream:
            if line.startswith(f"cpu{cpu} "):
                values = tuple(map(int, line.split()[1:]))
                return sum(values[:8]), values[7]
    raise RuntimeError("pinned CPU not found in /proc/stat")


def _once(kind, lock, pin, selector, model):
    start = time.perf_counter_ns()
    proc_start = time.process_time_ns()
    chosen = JoinedEngine(lock=lock, lock_sha256=pin) if kind == "fresh_lock" else selector
    selected = time.perf_counter_ns()
    if kind == "direct":
        session = TitanSession(
            worker=selector.worker, sha256=selector.worker_sha256, model=model, startup_timeout_ms=5000
        )
    else:
        session = chosen.open(model=model, startup_timeout_ms=5000)
    opened = time.perf_counter_ns()
    with session:
        result = session.generate("X", max_tokens=3, timeout_ms=5000)
        generated = time.perf_counter_ns()
    done = time.perf_counter_ns()
    proc = time.process_time_ns() - proc_start
    if (result.output, result.token_ids, result.finish_reason) != QUALITY:
        raise RuntimeError("quality drift; do not compare this benchmark")
    return {
        "wall": (done - start) / 1e6,
        "verify_selection": (selected - start) / 1e6,
        "startup": (opened - selected) / 1e6,
        "generation": (generated - opened) / 1e6,
        "close": (done - generated) / 1e6,
        "parent_cpu": proc / 1e6,
    }


def _stats(rows):
    out = {}
    for key in rows[0]:
        samples = sorted(row[key] for row in rows)
        out[key] = {"p50": statistics.median(samples), "p95": samples[math.ceil(0.95 * len(samples)) - 1]}
    return out


def _bench(cpu, args, model, selector):
    modes = ("fresh_lock", "reuse_lock", "direct_control")
    for mode in ("direct", *modes[:2]):
        for _ in range(12):
            _once(mode, args.lock, args.lock_sha256, selector, model)
    before = _host(cpu)
    matched = {mode: [] for mode in modes}
    for i in range(args.pairs):
        shift = i % len(modes)
        for mode in modes[shift:] + modes[:shift]:
            left, right = ("direct", "direct" if mode == "direct_control" else mode)
            if i % 2:
                second = _once(right, args.lock, args.lock_sha256, selector, model)
                first = _once(left, args.lock, args.lock_sha256, selector, model)
            else:
                first = _once(left, args.lock, args.lock_sha256, selector, model)
                second = _once(right, args.lock, args.lock_sha256, selector, model)
            matched[mode].append((first, second))
    after = _host(cpu)
    return {
        "cpu": cpu,
        "host_total_ticks": after[0] - before[0],
        "host_steal_ticks": after[1] - before[1],
        "pairs_per_mode": args.pairs,
        "warmups_per_path": 12,
        "fixture_sha256": MODEL,
        "quality_sha256": hashlib.sha256(json.dumps(QUALITY).encode()).hexdigest(),
        "titan_commit": selector.titan_commit,
        "engine_commit": selector.engine_commit,
        "worker_sha256": selector.worker_sha256,
        "stats_ms": {
            mode: {
                "direct": _stats([a for a, _ in rows]),
                "test": _stats([b for _, b in rows]),
                "paired_delta": _stats([{key: b[key] - a[key] for key in a} for a, b in rows]),
                "raw_pairs": rows,
            }
            for mode, rows in matched.items()
        },
    }


def main():
    if not sys.flags.isolated or sys.platform != "linux" or "PYTHONPATH" in os.environ:
        raise RuntimeError("requires isolated Linux python -I and no PYTHONPATH")
    installed = Path(nexus_simple.__file__).resolve()
    if installed.is_relative_to(ROOT) or not installed.is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError("benchmark a clean installed wheel, not the source tree")
    cores = os.sched_getaffinity(0)
    if len(cores) != 1:
        raise RuntimeError("pin the benchmark to one CPU with taskset")
    (cpu,) = cores
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--lock-sha256", required=True)
    parser.add_argument("--pairs", type=int, default=64)
    args = parser.parse_args()
    if args.pairs < 24 or args.pairs % 2:
        parser.error("--pairs must be an even number of at least 24")
    selector = JoinedEngine(lock=args.lock, lock_sha256=args.lock_sha256)
    blob = runpy.run_path(str(ROOT / "titan_native/tests/completion/process.py"))["fixture"]()
    if hashlib.sha256(blob).hexdigest() != MODEL:
        raise RuntimeError("fixture changed; do not compare against the pinned report")
    with tempfile.TemporaryDirectory() as work:
        model = Path(work) / "fixture.gguf"
        model.write_bytes(blob)
        print(json.dumps(_bench(cpu, args, model, selector), sort_keys=True))


if __name__ == "__main__":
    main()
