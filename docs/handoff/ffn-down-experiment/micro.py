"""Private read-only-model probe, not a Nexus public benchmark or code candidate."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUILD = Path(os.environ["NEXUS_057_BUILD"]).resolve()
MODEL = Path(os.environ["NEXUS_QWEN25_GGUF"]).resolve()
CAPTURE = HERE / "released-057-activations.f32"
LOGITS = HERE / "released-057-logits.f32"
RESULTS = HERE / "tile-ab-results.json"
LIB_SHA = "9d4910e89371535b0bfd459ffea906bd8533d6fb04c82055ecf24de597bd8968"
ELF_SHA = "9819546b792ad42ad76372da28dfbf69d6ed4686c98aff94e8cc0ea764425756"
MODEL_SHA = "7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed"
LOGITS_SHA = "58c6ddd8cff0ebf33bed97a68e60593636a789eaf2458623f60acc9cb892483a"
NS = 1_000_000_000
SEED = 17326
FIELDS = ("wall_ns", "cpu_ns")


def sha(p: Path) -> str:
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def call(affinity: str, *argv: object) -> list[dict]:
    done = subprocess.run(
        ["taskset", "-c", affinity, str(HERE / "prefill-tile"), *map(str, argv)],
        cwd=HERE,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        timeout=120,
        env={**os.environ, "LC_ALL": "C", "TMPDIR": str(HERE)},
    )
    return [json.loads(line) for line in done.stdout.splitlines()]


def host() -> dict:
    cpu = Path("/proc/cpuinfo").read_text().splitlines()
    model = next(s.split(":", 1)[1].strip() for s in cpu if s.startswith("model name"))
    return {"cpu": model, "kernel": os.uname().release, "allowed": sorted(os.sched_getaffinity(0))}


def pair_plan(a: str, competitor: str, seed: int) -> list[str]:
    comparisons = [a + competitor] * 3 + [competitor + a] * 3
    random.Random(seed).shuffle(comparisons)
    output = [a + a]
    for i, group in enumerate(comparisons):
        output.append(group)
        if i % 2:
            output.append(a + a)
    return output


def micro(cpu: int, layer: int, width: int, competitor: str) -> dict:
    seed = SEED + 100 * cpu + layer * 10 + width + ord(competitor)
    groups = pair_plan("A", competitor, seed)
    samples = call(str(cpu), "bench", MODEL, CAPTURE, layer, width, "".join(groups))
    assert len(samples) == 2 * len(groups)
    assert all(r["kind"] == "sample" and r["layer"] == layer for r in samples)
    assert {r["f32_values"] for r in samples} == {21 * 896}
    assert {r["released_block_output_values"] for r in samples} == {21 * 896}
    assert len({r["f32_fnv64"] for r in samples}) == 1
    assert {r["ordered_updates"] for r in samples} == {21 * 896 * 4864}
    assert {r["live_lease_bytes"] for r in samples} == {0}
    assert all(r["max_lease"] <= 1 << 20 for r in samples)
    all_groups = list(zip(groups, zip(samples[::2], samples[1::2], strict=True), strict=True))
    for label, (a, v) in all_groups:
        assert label == a["mode"] + v["mode"]
    control = [(a, v) for label, (a, v) in all_groups if label == "AA"]
    comparisons = [
        (a, v) if label[0] == "A" else (v, a)
        for label, (a, v) in all_groups
        if label != "AA"
    ]
    assert len(control) == 4 and len(comparisons) == 6
    ranges = {}
    qualifiers = []
    for key in FIELDS:
        aa = [abs(a[key] - v[key]) / a[key] for a, v in control]
        gains = [1 - v[key] / a[key] for a, v in comparisons]
        a_med = statistics.median(a[key] for a, _ in comparisons) / NS
        b_med = statistics.median(v[key] for _, v in comparisons) / NS
        ranges[key] = {
            "aa_max_pct": 100 * max(aa),
            "aa_caps_ms": [[a[key] / 1e6, v[key] / 1e6] for a, v in control],
            "median_gain_pct": 100 * statistics.median(gains),
            "min_gain_pct": 100 * min(gains),
            "max_gain_pct": 100 * max(gains),
            "a_median_s": a_med,
            "b_median_s": b_med,
            "wins": sum(x > 0 for x in gains),
        }
        qualifiers.append(max(aa) <= 0.10 and statistics.median(gains) >= 0.12
                          and min(gains) >= max(max(aa), 0.05))
    return {
        "cpu": cpu, "layer": layer, "tile": width, "comparison": f"A/{competitor}",
        "plan": groups, "temporal_seed": seed,
        "sample_definition": "21 projections of one real matrix, exact captured real activations, measured native micro only",
        "summary": ranges,
        "qualifies": competitor == "B" and all(qualifiers) and not any(r["major_faults"] for r in samples),
        "samples": samples,
    }


def save(report: dict) -> None:
    temp = HERE / "tile-ab-results.pending"
    temp.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    temp.replace(RESULTS)


def main() -> None:
    if sys.argv[1:] != ["--run"]:
        raise SystemExit("Use --run only on a quiet slot with the shared lock available")
    if RESULTS.exists() or CAPTURE.exists() or LOGITS.exists():
        raise SystemExit("Preserve the previous raw evidence: use a distinct scratch directory")
    with open(os.environ.get("NEXUS_BENCH_LOCK", "/tmp/nexus-benchmark.lock"), "a+b") as lock:
        # Use a shared lock; do not time against another run.
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert sha(BUILD / "nexus-titan") == ELF_SHA
        assert sha(BUILD / "libtitan_numeric.a") == LIB_SHA
        assert MODEL.stat().st_size == 428_730_208 and sha(MODEL) == MODEL_SHA
        report = {
            "status": "RUNNING",
            "host": host(),
            "worker": {"release": "0.8.57", "commit": "8175e0536a0b1937db8d7352c8e7cae49e9f0ceb",
                       "sha256": ELF_SHA, "libtitan_numeric_sha256": LIB_SHA},
            "probe_sha256": sha(HERE / "prefill-tile"),
            "probe_source_sha256": sha(HERE / "prefill_tile.cpp"),
            "model_stat": {k: getattr(MODEL.stat(), k) for k in ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")},
            "model_sha256": MODEL_SHA,
            "window_bytes": 1 << 20,
            "positions": 21,
            "gates": {
                "noselect_max_absolute_aa_noise_pct": 10,
                "median_benefit_pct": 12,
                "min_benefit_pct": 5,
                "every_paired_benefit_exceeds_aa_max": True,
                "no_major_faults": True,
                "cpu_and_wall": True,
                "all_cases_exact_f32": True,
                "retains_all_samples_including_noise": True,
                "main_a_b_controls": "cpu4 layers 0/11/23 width8; CPU5 independent width8 layer 11",
                "a_c_width1_control": "CPU4/layer11, separates adapter overhead from tiling",
            },
            "blocks": [],
        }
        save(report)
        report["untimed_guards"] = call("4", "guard", MODEL)
        assert report["untimed_guards"][0]["result"] == "PASS"
        save(report)
        start = time.monotonic()
        cap = call("4,5", "capture", MODEL, CAPTURE, LOGITS)
        cap_s = time.monotonic()-start  # Only a one-shot correctness capture cost, not benchmark latency.
        assert len(cap) == 1 and cap[0]["kind"] == "capture"
        assert sha(LOGITS) == LOGITS_SHA
        report["capture"] = {**cap[0], "act_sha256": sha(CAPTURE), "logits_sha256": LOGITS_SHA,
                             "spent_s_not_a_benchmark": cap_s}
        save(report)
        print(json.dumps({"capture": report["capture"]}, sort_keys=True), flush=True)

        groups = ((4, 0, 8, "B"), (4, 11, 8, "B"), (4, 23, 8, "B"), (5, 11, 8, "B"),
                  (4, 11, 1, "C"))
        for args in groups:
            block = micro(*args)
            report["blocks"].append(block)
            save(report)
            print(json.dumps({k: v for k, v in block.items() if k != "samples"}, sort_keys=True), flush=True)

        final = {k: getattr(MODEL.stat(), k) for k in report["model_stat"]}
        assert final == report["model_stat"] and sha(MODEL) == MODEL_SHA
        report["status"] = "COMPLETE"
        report["primary_all_qualified"] = all(r["qualifies"] for r in report["blocks"] if r["tile"] == 8)
        report["limits"] = ("This is one real down matrix at a time with released-graph activations. "
                            "No generation, p95, causal-prefill runtime or public speed/RSS claim. "
                            "Logical weight bytes are not disk I/O. RSS high-water is process-wide and not per mode.")
        save(report)
        print(json.dumps({"result": str(RESULTS), "primary_all_qualified": report["primary_all_qualified"]}), flush=True)


if __name__ == "__main__":
    main()
