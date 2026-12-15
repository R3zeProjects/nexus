"""One private S25 binary: native decoder A, clone with block FE B, window FE C."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import platform
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
AB_RUN = BASE / "q4_ordered" / "run.py"
SPEC = importlib.util.spec_from_file_location("ordered_ab", AB_RUN)
assert SPEC is not None and SPEC.loader is not None
ab = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ab)
ab.ENV_KEY = "NEXUS_QCPU_Q4_FE_TRIAL"
real = ab.real
SOURCE = "5f7041492c12f18452e6d42dbb970f9de6462c5f"
NATIVE_TREE = "c9db7cef583efb71dad8863b5171e74d53b33770"
MODES = ("a", "b", "c")
MICRO_KEYS = ("decode_micro_ms", "decode_micro_cpu_ms", "matvec_ms", "matvec_cpu_ms")
SIDES = ("stock", *MODES, "public074")
ORDERS = (
    ("stock", "a", "b", "c", "public074"),
    ("b", "c", "public074", "stock", "a"),
    ("public074", "a", "c", "b", "stock"),
    ("c", "stock", "a", "public074", "b"),
    ("a", "public074", "stock", "b", "c"),
)


def native_call(args, model, side, ids, expected, prompt):
    data = prompt.encode("utf-8")
    exe = args.worker if side == "stock" else args.trial
    mode = side if side in MODES else None
    m, stdout, stderr = ab.process(ab.native(exe, model), data, args.cpu, mode=mode)
    row = ab.ok(m, stdout, stderr)
    qual, why = real.validate("engine_a_046", m, [row], ids, expected)
    real.required(qual is not None, f"{side}: {why}")
    return m, stdout


def check_raw(args, model, case, ids, expected, prompt):
    native = {}
    frames = {}
    for side in ("stock", *MODES):
        exe = args.worker if side == "stock" else args.trial
        mode = side if side in MODES else None
        m, stdout, stderr = ab.process(ab.native(exe, model, ids), b"", args.cpu, mode=mode, limit=8 << 20)
        result = ab.ok(m, stdout, stderr)
        real.required(
            result["protocol"] == "titan-qwen2-ids/1"
            and result["ids"] == expected["ids"]
            and result["prefill"] == len(ids)
            and result["decode"] == real.STEPS - 1
            and len(result["logits"]) == 151_936,
            f"{case}/{side}: raw route/shape mismatch",
        )
        native[side] = {"stdout_sha256": m["stdout_sha256"], "logit_words": len(result["logits"])}
        frames[side] = stdout
    real.required(
        all(f == frames["stock"] for f in frames.values()), f"{case}: full raw logit stdout differs"
    )
    m, rows = real.child([args.raw074, model, str(real.STEPS)], prompt.encode("utf-8"), args.cpu)
    legacy, why = real.validate("nexus_074_direct", m, rows, ids, expected)
    real.required(legacy is not None, f"{case}: raw 0.7.4 IDs/bytes: {why}")
    return {
        "stock_a_b_c_full_stdout_equal": True,
        "workers": native,
        "input_ids": ids,
        "output_ids": expected["ids"],
        "raw074_input_ids": legacy["input_ids"],
        "raw074_output_ids": legacy["ids"],
        "raw074_bytes_hex": legacy["bytes_hex"],
        "raw074_full_logits": "NOT RUN: not provided by fixed-length driver",
    }


def micro_validate(records):
    real.required(len(records) == 3 and records[0]["event"] == "synthetic", "micro set")
    r = records[0]
    real.required(
        r["scale_words_compared"] == 12_189_696
        and r["nonfinite_scale_refusals"] == 12_288
        and r["matvec_words_compared"] == 2112
        and r["callback_scenarios"] == 9
        and r["modes_per_callback"] == 3
        and r["other_errors_per_mode"] == 14,
        "missing synthetic coverage",
    )
    for row in records[1:]:
        real.required(
            row["event"] == "matrix"
            and row["matvec_words_compared"] > 0
            and row["decode_words_compared"] > 0,
            "missing matrix parity",
        )
        for key in MICRO_KEYS:
            real.required(
                set(row[key]) == set(MODES)
                and all(
                    len(v) == 42 and all(math.isfinite(x) and x > 0 for x in v) for v in row[key].values()
                ),
                f"missing 42 timing samples in {key}",
            )


def gain(a, b, key):
    return a[key] / b[key] - 1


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
        ("public074", ab.PUBLIC),
        ("raw074", ab.RAW074),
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
        and old["executable_sha256"]["public074"] == ab.PUBLIC
        and old["executable_sha256"]["reference074"] == ab.RAW074
        and old["executable_sha256"]["worker"] == real.WORKER,
        "prequalification provenance",
    )
    args.reference074 = args.raw074
    args.upstream = None
    legacy = real.runner(args, model)
    mic, micro_stdout, micro_stderr = ab.process([args.micro, model], b"", args.cpu)
    real.required(mic["exit"] == 0 and not micro_stderr, f"microbench: {micro_stderr[:400]!r}")
    micro_rows = [json.loads(line) for line in micro_stdout.splitlines()]
    micro_validate(micro_rows)
    for row in micro_rows[1:]:
        print(
            row["tensor"]
            + " compute micro CPU(ms) "
            + str({m: round(statistics.median(row["decode_micro_cpu_ms"][m]), 5) for m in MODES})
            + " matvec CPU(ms) "
            + str({m: round(statistics.median(row["matvec_cpu_ms"][m]), 5) for m in MODES}),
            file=sys.stderr,
            flush=True,
        )

    result = {}
    aa_noise = []
    margins = {"stock_to_c": [], "a_to_b": [], "b_to_c": [], "a_to_c": []}
    cpu_margins = {k: [] for k in margins}
    rss_c_extra = []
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
        print(
            f"{case} raw full logits/IDs PASS (stock/A/B/C; raw .74 IDs+bytes)", file=sys.stderr, flush=True
        )
        record = {"prompt": prompt, "input_ids": ids, "raw": raw, "trials": []}
        aa0, sa = native_call(args, model, "a", ids, expected, prompt)
        aa1, sb = native_call(args, model, "a", ids, expected, prompt)
        real.required(sa == sb, "A/A frames changed in the same private binary")
        noise = max(aa0["wall_ms"], aa1["wall_ms"]) / min(aa0["wall_ms"], aa1["wall_ms"]) - 1
        aa_noise.append(noise)
        record["same_binary_a_a"] = {"runs": [aa0, aa1], "unordered_wall_delta": noise}
        if case == "ascii":
            off, off_bytes = native_call(args, model, "trial_off", ids, expected, prompt)
            real.required(off_bytes == sa, "unset trial mode does not produce the reference frame")
            record["trial_unset_reference"] = off
        for i in range(args.repeats):
            order = ORDERS[i]
            measures = {}
            frames = {}
            for side in order:
                if side == "public074":
                    m, rows = legacy("nexus_074_public", prompt)
                    value, why = real.validate("nexus_074_public", m, rows, ids, expected, raw074)
                    real.required(value is not None, f"{case}/public074/{i + 1}: {why}")
                else:
                    m, frames[side] = native_call(args, model, side, ids, expected, prompt)
                measures[side] = m
            real.required(all(f == frames["stock"] for f in frames.values()), "native text frame mismatch")
            wall_gain = {}
            cpu_gain = {}
            for left, right in (("stock", "c"), ("a", "b"), ("b", "c"), ("a", "c")):
                k = left + "_to_" + right
                wall_gain[k] = gain(measures[left], measures[right], "wall_ms")
                cpu_gain[k] = gain(measures[left], measures[right], "cpu_ms")
                margins[k].append(wall_gain[k])
                cpu_margins[k].append(cpu_gain[k])
            rss = measures["c"]["rss_peak_kib"] - measures["stock"]["rss_peak_kib"]
            rss_c_extra.append(rss)
            record["trials"].append(
                {
                    "order": order,
                    "measurement": measures,
                    "identical_full_frame": True,
                    "paired_wall_gain": wall_gain,
                    "paired_cpu_gain": cpu_gain,
                    "c_minus_stock_peak_kib": rss,
                }
            )
            print(
                f"{case} {i + 1}/{args.repeats}: "
                + " ".join(f"{side}={m['wall_ms']:.1f}ms" for side, m in measures.items()),
                file=sys.stderr,
                flush=True,
            )
        record["median"] = {
            side: {
                k: statistics.median(row["measurement"][side][k] for row in record["trials"])
                for k in ("wall_ms", "cpu_ms", "rss_peak_kib")
            }
            for side in SIDES
        }
        result[case] = record
    failures = {}
    for name, data, reason, kwargs in (
        ("short_weight_budget", b"Hello, world!", "weight_limit", {"weight": real.WEIGHT - 1}),
        ("invalid_input_utf8", b"\xff", "invalid_utf8", {}),
        ("short_window", b"Hello, world!", "window_too_small", {"window": 17}),
    ):
        frames = []
        for side in ("stock", *MODES):
            worker = args.worker if side == "stock" else args.trial
            m, stdout, stderr = ab.process(
                ab.native(worker, model, **kwargs), data, args.cpu, mode=side if side in MODES else None
            )
            real.required(
                m["exit"] == 6 and not stderr and json.loads(stdout) == {"event": "error", "reason": reason},
                f"{name}/{side}: error handling",
            )
            frames.append(stdout)
        real.required(all(f == frames[0] for f in frames), f"{name}: error frame changed")
        failures[name] = {"reason": reason, "identical_stdout": True, "exit": 6}
    m, stdout, stderr = ab.process(ab.native(args.trial, model), b"Hello, world!", args.cpu, mode="unknown")
    real.required(
        m["exit"] == 6
        and not stderr
        and json.loads(stdout) == {"event": "error", "reason": "invalid_method"},
        "invalid selector did not reject explicitly",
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
    host = next(
        line.partition(":")[2].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )
    threshold = max(0.10, max(aa_noise))
    qualifies = (
        args.repeats >= 3
        and min(margins["stock_to_c"]) > threshold
        and min(margins["b_to_c"]) > threshold
        and min(cpu_margins["stock_to_c"]) > 0
        and min(cpu_margins["b_to_c"]) > 0
        and max(rss_c_extra) <= 1024
    )
    report = {
        "scope": "A/B/C private diagnostics, no release, no default path",
        "source": SOURCE,
        "native_tree_before_probe": NATIVE_TREE,
        "public074_source": real.BASE074,
        "candidate_version": "0.8.46",
        "executable_sha256": pins,
        "inputs_sha256": {
            "trial_patch": real.sha(HERE / "trial.patch"),
            "runner": real.sha(HERE / "run.py"),
            "prior_runner_helpers": real.sha(AB_RUN),
            "qualification_report": real.sha(published_path),
        },
        "model": {"sha256": real.MODEL_SHA, "size_bytes": real.MODEL_BYTES, "revision": real.MODEL_REF},
        "host": {
            "cpu_model": host,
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
            "micro": "42 samples/mode, nearest-rank p95 of wall, thread CPU separately",
            "one_shot_p95": "NOT RUN: too few repetitions per case/mode",
            "phase_time": "NOT RUN: no equivalent internal clocks in this trial",
            "physical_io": "NOT RUN",
            "quality": "exact F32 logits and IDs/bytes on the small corpus; no general quality claim",
            "logical_gate": ">=3 repeats/case. Every C vs B and C vs stock wall gain > max(10%, max A/A delta); "
            "every CPU gain positive and C peak RSS increases by at most 1 MiB vs stock",
        },
        "gate": {
            "threshold": threshold,
            "largest_aa_noise": max(aa_noise),
            "minimum_wall_gains": {k: min(v) for k, v in margins.items()},
            "minimum_cpu_gains": {k: min(v) for k, v in cpu_margins.items()},
            "max_c_rss_extra_kib": max(rss_c_extra),
            "qualifies_for_next_review": qualifies,
        },
        "micro": micro_rows,
        "micro_process_inclusive": mic,
        "cases": result,
        "error_parity": failures,
        "invalid_trial_selector": "invalid_method",
    }
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
