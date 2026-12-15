"""One final paired scratch adapter correction; preserve all raw controls."""
from __future__ import annotations

import fcntl
import json
import os
import random
import runpy
import statistics
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
M = runpy.run_path(str(HERE / "micro.py"))
MODEL = M["MODEL"]
ACT = M["CAPTURE"]
EXE = HERE / "prefill-tile-block-local"
SRC = HERE / "prefill_tile_block_local.cpp"
OUT = HERE / "block-local-control.json"
ORIGINAL = HERE / "tile-ab-results.json"
CPU_FIELDS = ("wall_ns", "cpu_ns")


def bench(cpu, mode, *args):
    p = subprocess.run(
        ["taskset", "-c", str(cpu), str(EXE), mode, str(MODEL), *map(str, args)],
        cwd=HERE, check=True, text=True, capture_output=True, timeout=60,
    )
    return [json.loads(line) for line in p.stdout.splitlines()]


def summarise(groups, anchor, tested, aa, control_max):
    pairs = [({r["mode"]: r for r in trio}[anchor], {r["mode"]: r for r in trio}[tested])
             for trio in groups]
    assert len(pairs) == 6 and len(aa) == 4
    fields = {}
    for key in CPU_FIELDS:
        gains = [100 * (1 - b[key] / a[key]) for a, b in pairs]
        bound = 100 * control_max[key]
        fields[key] = {
            "aa_max_pct": bound,
            "a_median_ms": statistics.median(a[key] for a, _ in pairs) / 1e6,
            "b_median_ms": statistics.median(b[key] for _, b in pairs) / 1e6,
            "paired_gain_pct": gains,
            "median_gain_pct": statistics.median(gains),
            "worst_gain_pct": min(gains),
            "qualifies": bound <= 10 and statistics.median(gains) >= 12 and min(gains) >= max(5, bound),
        }
    return fields


def main():
    if OUT.exists():
        raise SystemExit("Preserve the preregistered first control")
    digest = M["sha"]
    prior = json.loads(ORIGINAL.read_text())
    assert prior["status"] == "COMPLETE" and prior["primary_all_qualified"] is False
    assert digest(ACT) == prior["capture"]["act_sha256"]
    assert {k: getattr(MODEL.stat(), k) for k in prior["model_stat"]} == prior["model_stat"]
    report = {
        "scope": "21 exact .57 middle-layer down activations, same 1 MiB Store, no runtime changes",
        "model_sha256": prior["model_sha256"],
        "capture_sha256": prior["capture"]["act_sha256"],
        "source_sha256": digest(SRC),
        "binary_sha256": digest(EXE),
        "initial_probe_report_sha256": digest(ORIGINAL),
        "variables": {"A": "published .57 repeated matvec", "C": "block-local adapter tile1",
                      "B": "same block-local adapter tile8"},
        "rule": "Six balanced triples bracketed by four A/A; both pinned CPUs; for both metrics "
                "AA max <= 10%, median gain >= 12%, worst >= max(AA,5%), no major faults. "
                "Require both A/B and C/B on both CPUs for positive control conclusion.",
        "blocks": [],
    }
    with open(os.environ.get("NEXUS_BENCH_LOCK", "/tmp/nexus-benchmark.lock"), "a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert digest(MODEL) == prior["model_sha256"]
        report["untimed_guards"] = bench(4, "guard")
        assert report["untimed_guards"][0]["result"] == "PASS"
        for cpu in (4, 5):
            ordered = ["ABC", "ACB", "BAC", "BCA", "CAB", "CBA"]
            random.Random(17388 + cpu).shuffle(ordered)
            plan = ["AA"]
            for i, trip in enumerate(ordered, 1):
                plan.append(trip)
                if i % 2 == 0:
                    plan.append("AA")
            samples = bench(cpu, "bench", ACT, 11, 8, "".join(plan))
            assert len(samples) == sum(map(len, plan))
            assert {r["released_block_output_values"] for r in samples} == {18816}
            assert {r["ordered_updates"] for r in samples} == {91521024}
            assert len({r["f32_fnv64"] for r in samples}) == 1
            assert {r["live_lease_bytes"] for r in samples} == {0}
            assert {r["max_lease"] for r in samples} == {1048572}
            controls = []
            groups = []
            current = iter(samples)
            for tag in plan:
                block = [next(current) for _ in tag]
                assert "".join(r["mode"] for r in block) == tag
                (controls if tag == "AA" else groups).append(block)
            aa = {key: max(abs(a[key]-b[key])/a[key] for a,b in controls) for key in CPU_FIELDS}
            comparisons = {f"{a}/{b}": summarise(groups, a, b, controls, aa)
                           for a,b in (("A","B"), ("A","C"), ("C","B"))}
            major = sum(r["major_faults"] for r in samples)
            result = {
                "cpu": cpu, "layer": 11, "plan": plan, "summary": comparisons,
                "qualifies": not major and all(comparisons[k][f]["qualifies"]
                                                for k in ("A/B", "C/B") for f in CPU_FIELDS),
                "major_faults": major,
                "result_f32_fnv64": samples[0]["f32_fnv64"],
                "samples": samples,
            }
            report["blocks"].append(result)
            print(json.dumps({k: v for k,v in result.items() if k != "samples"}, sort_keys=True), flush=True)
        assert {k: getattr(MODEL.stat(), k) for k in prior["model_stat"]} == prior["model_stat"]
        report["qualified_both_cpus"] = all(x["qualifies"] for x in report["blocks"])
        OUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        print(json.dumps({"result": str(OUT), "qualified_both_cpus": report["qualified_both_cpus"]}), flush=True)


if __name__ == "__main__":
    main()
