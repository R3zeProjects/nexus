"""Comparable native measurements: separate generation, prefix reuse and answer savings."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from dataclasses import replace
from pathlib import Path

import psutil

from .memory import NexusMemory
from .native_engine import NativeConfig, NexusSession
from .native_metrics import MIB, nvidia
from .verify_rewrite import BYTES, SHA256, processor, sha256

SHARED = (
    "This is an inventory transcription check. Read the final label and return only that label. "
    "Do not give a list or add an explanation. The label is printed on the outside of a sealed box "
    "kept in an archive. There are several other boxes in the room. Ignore the room description. "
    "The final label to transcribe is: "
)
WORK = {
    "decode32": (False, False, ["Once upon a time, in a small village in the mountains,"]),
    "repeats_without_reuse": (False, False, ["amber", "green", "amber", "amber", "green"]),
    "uncached": (False, False, ["amber", "green", "violet"]),
    "prefix": (True, False, ["amber", "green", "violet"]),
    "repeats": (True, True, ["amber", "green", "amber", "amber", "green"]),
}


def exact(config):
    with (
        NexusMemory(embed_provider="hash_offline", use_bpcn=False, vector_backend="memory") as mem,
        NexusSession(config) as session,
    ):
        mem.ingest("The frequency of Sensor Zorb is 91 MHz.")
        rows = [session.ask(mem, "What is the frequency of Sensor Zorb?", allow_exact=True) for _ in range(5)]
        no_model = session.pid is None
        return {
            "answers": [r["output"] for r in rows],
            "worker_never_started": no_model,
            "generator_calls": sum(r["generator_calls"] for r in rows),
            "ok": no_model and all(r["output"] == "91 MHz" and r["path"] == "nexus_memory" for r in rows),
        }


def suite(s, reuse, cache, labels, limit, raw=False):
    s.reset()
    t = time.perf_counter()
    rows = [
        s.generate(
            label if raw else SHARED + label,
            max_tokens=32 if raw else limit,
            chat=not raw,
            reuse=reuse,
            cache=cache,
        )
        for label in labels
    ]
    wall = time.perf_counter() - t
    tokens = sum(x["generated_tokens"] for x in rows)
    # Answer hits are not inference. Return a token rate only on all-generator suites.
    calls = sum(x["generator_calls"] for x in rows)
    return {
        "wall_s": wall,
        "generator_calls": calls,
        "generated_tokens": tokens,
        "wall_tokens_s": tokens / wall if calls == len(labels) else None,
        "input_evaluated": sum(x["prompt_tokens_evaluated"] for x in rows),
        "reused": sum(x["reused_tokens"] for x in rows),
        "labels_matched": None
        if raw
        else sum(x["output"].strip().casefold() == label for x, label in zip(rows, labels)),
        "rows": rows,
    }


def soak(s, seconds, limit):
    start = time.perf_counter()
    n = tokens = 0
    worst = 0.0
    incomplete = 0
    misses = 0
    while time.perf_counter() - start < seconds:
        label = ("amber", "green", "violet")[n % 3]
        r = s.generate(f"Job {n}. " + SHARED + label, chat=True, cache=False, reuse=True, max_tokens=limit)
        if r["generator_calls"] != 1 or not r["generated_tokens"] or not r["ttft_ms"]:
            raise RuntimeError("missing generation sample during sustained test")
        tokens += r["generated_tokens"]
        n += 1
        worst = max(worst, r["ttft_ms"])
        misses += int(r["output"].strip().casefold() != label)
        incomplete += int(r["finish_reason"] != "stop")
    elapsed = time.perf_counter() - start
    return {
        "duration_s": elapsed,
        "requests": n,
        "generated_tokens": tokens,
        "wall_tokens_s": tokens / elapsed,
        "max_ttft_ms": worst,
        "incomplete": incomplete,
        "label_mismatches": misses,
    }


def one(cfg, name, args, record):
    record.update(name=name)
    session = NexusSession(cfg)
    try:
        record["ready"] = session.start()
        record["at_load"] = session.detail()
        record["first"] = session.generate(
            "Reply with the single word Ready.", chat=True, max_tokens=8, cache=False
        )
        record["warm"] = session.generate(
            "Reply with the single word Ready.", chat=True, max_tokens=8, cache=False, reuse=False
        )
        if args.workload:
            record["groups"] = {
                key: suite(session, reuse, cache, labels, args.limit, raw=key == "decode32")
                for key, (reuse, cache, labels) in WORK.items()
            }
            g = record["groups"]
            for key, base in [("prefix", "uncached"), ("repeats", "repeats_without_reuse")]:
                g[key]["matches_no_reuse"] = [r["token_ids"] for r in g[key]["rows"]] == [
                    r["token_ids"] for r in g[base]["rows"]
                ]
        if args.seconds:
            record["sustained"] = soak(session, args.seconds, args.limit)
        record["after"] = session.detail()
        record["status"] = session.status()
    finally:
        session.close()
        record["meter"] = session.telemetry


def compare(runs):
    summary = {}
    for name in ("upstream", "nexus"):
        group = [x for x in runs if x["name"] == name and x.get("groups")]
        if not group:
            continue
        summary[name] = {}
        for key in WORK:
            xs = [x["groups"][key] for x in group]
            summary[name][key] = {
                "median_wall_s": statistics.median(x["wall_s"] for x in xs),
                "median_wall_tokens_s": statistics.median(x["wall_tokens_s"] for x in xs)
                if all(x["wall_tokens_s"] is not None for x in xs)
                else None,
                "matches_no_reuse": [x.get("matches_no_reuse") for x in xs],
                "generator_calls": [x["generator_calls"] for x in xs],
                "input_evaluated": [x["input_evaluated"] for x in xs],
                "generated_tokens": [x["generated_tokens"] for x in xs],
                "label_matches": [x["labels_matched"] for x in xs],
            }
    if "upstream" in summary and "nexus" in summary:
        for key in WORK:
            outputs = [
                [row["token_ids"] for row in x["groups"][key]["rows"]] for x in runs if x.get("groups")
            ]
            same = all(x == outputs[0] for x in outputs)
            g = summary["nexus"][key]
            g["token_parity"] = same
            g["upstream_over_nexus_wall"] = (
                summary["upstream"][key]["median_wall_s"] / g["median_wall_s"] if same else None
            )
    return summary


def gates(report):
    record = next((x for x in report.get("runs", []) if x.get("name") == "nexus"), {})
    ready = record.get("ready", {})
    meter = record.get("meter") or {}
    peak = meter.get("max", {})
    status = record.get("status", {})
    low = meter.get("min", {})
    device = report.get("device") or {}
    soak = record.get("sustained", {})
    ws = max(
        status.get("peak_working_bytes", 0),
        peak.get("working_bytes", 0),
        (record.get("after") or {}).get("VmHWM_bytes", 0),
    )
    dedicated = peak.get("process_dedicated_bytes")
    if (
        not meter.get("device_samples")
        or meter.get("process_gpu_samples") != meter.get("device_samples")
        or meter.get("gpu_errors")
    ):
        dedicated = None
    actual = ready.get("gpu_logical_tensor_bytes") or 0
    return {
        "no_errors": "error" not in report and bool(status),
        "windows_vulkan": report.get("platform") == "Windows"
        and ready.get("backend") == "Vulkan"
        and bool(status.get("vulkan")),
        "correct_gguf": report.get("sha256") == SHA256 and report.get("bytes") == BYTES,
        "target_cpu": "1700x" in report.get("processor", "").casefold(),
        "target_host_ram": 30000 <= report.get("host_mib", 0) <= 34000,
        "target_gpu": "4060 ti" in device.get("name", "").casefold() and device.get("total_mib", 0) >= 15000,
        "resident_gpu_weights": actual > 0 and ready.get("gpu_model_buffer_bytes", 0) > 0,
        "logical_weights_within_cap": 0 < actual <= ready.get("gpu_weight_budget_mib", 0) * MIB,
        "sampled_headroom": (low.get("device_free_mib") or 0) >= 2048
        and (low.get("available_ram_bytes") or 0) >= 4096 * MIB,
        "no_missing_device_or_host_samples": meter.get("device_samples", 0) > 0
        and meter.get("host_samples", 0) > 0
        and meter.get("gpu_errors") == 0
        and meter.get("host_errors") == 0,
        "peak_working_set_le_5gib": None if not ws else ws <= 5120 * MIB,
        "sampled_process_dedicated_le_5gib": None if dedicated is None else dedicated <= 5120 * MIB,
        "one_hour": soak.get("duration_s", 0) >= 3600,
        "throughput_ge_10": soak.get("wall_tokens_s", 0) >= 10,
        "first_and_sustained_ttft_lt_1s": 0 < (record.get("first", {}).get("ttft_ms") or 0) < 1000
        and 0 < soak.get("max_ttft_ms", 0) < 1000,
        "label_task_complete": bool(soak) and not soak.get("incomplete") and not soak.get("label_mismatches"),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", required=True, type=Path)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument(
        "--reference", type=Path, help="matched harness linked to pinned, unmodified upstream library"
    )
    p.add_argument("--reference-gpu-layers", type=int)
    p.add_argument(
        "--target",
        action="store_true",
        help="verify the exact Qwen4 GGUF and use the 3328 MiB Windows profile",
    )
    p.add_argument("--gpu-mib", type=int)
    p.add_argument("--device", help="exact ggml device name; --target defaults to Vulkan0")
    p.add_argument("--vk-local-mib", type=int, default=0)
    p.add_argument("--vk-host-mib", type=int, default=0)
    p.add_argument("--vk-memory", choices=("auto", "local", "mapped"), default="auto")
    p.add_argument("--vk-queue", choices=("auto", "compute", "transfer"), default="auto")
    p.add_argument("--vk-nodes", type=int, default=0)
    p.add_argument("--sync-chunk", action="store_true")
    p.add_argument("--threads", type=int)
    p.add_argument("--threads-batch", type=int)
    p.add_argument("--context", type=int, default=2048)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--ubatch", type=int, default=32)
    p.add_argument("--working-mib", type=int, default=0, help="optional cooperative process RSS stop")
    p.add_argument("--ram-reserve-mib", type=int)
    p.add_argument("--gpu-reserve-mib", type=int, default=2048)
    p.add_argument("--snapshots-mib", type=int, default=0)
    p.add_argument("--stride", type=int, default=128)
    p.add_argument("--split-experts", action="store_true")
    p.add_argument("--moe-cache-mib", type=int, default=0)
    p.add_argument("--cpu-share-percent", type=int, default=0)
    p.add_argument("--no-repack", action="store_true")
    p.add_argument("--k-cache", choices=["f16", "q8_0", "q4_0"], default="f16")
    p.add_argument("--v-cache", choices=["f16", "q8_0", "q4_0"], default="f16")
    p.add_argument(
        "--workload", action="store_true", help="compare distinct prompts, prefixes and duplicates"
    )
    p.add_argument("--seconds", type=int, default=0)
    p.add_argument("--limit", type=int, default=12)
    p.add_argument("--require-target", action="store_true")
    args = p.parse_args(argv)
    if args.output.exists() or args.output.suffix.lower() != ".json":
        p.error("choose a new .json report path")
    if args.seconds < 0 or args.limit < 1 or args.limit >= args.context:
        p.error("invalid workload")
    if args.reference and (
        args.vk_local_mib
        or args.vk_host_mib
        or args.vk_nodes
        or args.vk_memory != "auto"
        or args.vk_queue != "auto"
    ):
        p.error("reference has no Nexus Vulkan extensions; compare only matched default policies")
    if args.reference and (args.seconds or args.split_experts or not args.workload):
        p.error("--reference requires --workload, no --seconds and no --split-experts")
    if args.require_target and (not args.target or args.reference or args.seconds < 3600):
        p.error("--require-target needs --target --seconds 3600 or longer without a comparator")
    gpu_mib = args.gpu_mib if args.gpu_mib is not None else (3328 if args.target else 0)
    threads = args.threads if args.threads is not None else (8 if args.target else 4)
    if args.reference and gpu_mib and not args.reference_gpu_layers:
        p.error("specify matched --reference-gpu-layers, then inspect measured placements")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    report = {
        "model": args.model.name,
        "processor": processor(),
        "platform": platform.system(),
        "host_mib": psutil.virtual_memory().total // MIB,
        "device": nvidia() if gpu_mib else None,
        "note": "One model hash before the run warms the filesystem. First means process/model cold, not SSD cold.",
        "runs": [],
    }
    try:
        report["bytes"] = args.model.stat().st_size
        if args.target and report["bytes"] != BYTES:
            raise ValueError("unexpected_target_size")
        report["sha256"] = sha256(args.model)
        if args.target and report["sha256"] != SHA256:
            raise ValueError("unexpected_target_sha256")
        cfg = NativeConfig(
            args.engine,
            args.model,
            context=args.context,
            threads=threads,
            threads_batch=args.threads_batch or threads,
            batch=args.batch,
            ubatch=args.ubatch,
            gpu_mib=gpu_mib,
            device=args.device or ("Vulkan0" if args.target and gpu_mib else None),
            vk_local_mib=args.vk_local_mib,
            vk_host_mib=args.vk_host_mib,
            vk_memory=args.vk_memory,
            vk_queue=args.vk_queue,
            vk_nodes=args.vk_nodes,
            sync_chunk=args.sync_chunk,
            working_mib=args.working_mib,
            ram_reserve_mib=args.ram_reserve_mib
            if args.ram_reserve_mib is not None
            else (4096 if args.target else 0),
            gpu_reserve_mib=args.gpu_reserve_mib,
            snapshots_mib=args.snapshots_mib,
            stride=args.stride,
            split_experts=args.split_experts,
            moe_cache_mib=args.moe_cache_mib,
            cpu_share_percent=args.cpu_share_percent,
            k_cache=args.k_cache,
            v_cache=args.v_cache,
            repack=not args.no_repack,
        )
        report["settings"] = {k: v for k, v in vars(cfg).items() if k not in ("model", "executable")}
        report["memory"] = exact(cfg)
        sequence = ["upstream", "nexus", "nexus", "upstream"] if args.reference else ["nexus"]
        for name in sequence:
            row = {}
            report["runs"].append(row)
            conf = (
                cfg
                if name == "nexus"
                else replace(cfg, executable=args.reference, gpu_layers=args.reference_gpu_layers)
            )
            one(conf, name, args, row)
            if row["ready"]["product"] != ("nexus-engine" if name == "nexus" else "llama.cpp-reference"):
                raise RuntimeError("incorrect_binary_identity")
        report["comparison"] = compare(report["runs"])
        report["matching_gpu_buffer_bytes"] = (
            len({x["ready"]["gpu_model_buffer_bytes"] for x in report["runs"]}) == 1
        )
        if not report["matching_gpu_buffer_bytes"] and args.reference:
            for group in report["comparison"]["nexus"].values():
                group["upstream_over_nexus_wall"] = None
    except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001 - preserve partial evidence even on cancellation
        report["error"] = f"{type(exc).__name__}: {exc}"
    report["checks"] = gates(report)
    checks = report["checks"]
    runs = [r for r in report["runs"] if r.get("name") == "nexus"]
    meter = (runs[0].get("meter") or {}) if runs else {}
    used = meter.get("max", {}).get("device_used_mib")
    report["memory_5_5"] = {
        k: checks[k] for k in ("peak_working_set_le_5gib", "sampled_process_dedicated_le_5gib")
    }
    report["legacy"] = {
        k: checks[k] for k in ("throughput_ge_10", "first_and_sustained_ttft_lt_1s", "one_hour")
    }
    report["legacy"]["sampled_process_dedicated_lt_3gib"] = (
        None
        if checks["sampled_process_dedicated_le_5gib"] is None
        else meter["max"]["process_dedicated_bytes"] < 3072 * MIB
    )
    report["legacy"]["sampled_whole_device_lt_3gib"] = (
        None if used is None or meter.get("gpu_errors") else used < 3072
    )
    report["target_technical_checks_passed"] = all(v is True for v in checks.values())
    report["human_quality_review_required"] = True
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    print(
        json.dumps(
            {k: report.get(k) for k in ("error", "checks", "comparison", "target_technical_checks_passed")},
            indent=2,
        )
    )
    if "error" in report:
        return 1
    if args.require_target and not report["target_technical_checks_passed"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
