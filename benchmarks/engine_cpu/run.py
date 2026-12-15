"""Paired CPU diagnostics for the standalone S17–S21 decoder; no network or new engine backend."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import runpy
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TRAINED = "61b50d457809a5194818fd22e6724b456cd7bb9a6264c52c8110684c53f3704a"
METRICS = (
    "open_ns",
    "request_ns",
    "prefill_ns",
    "decode_ns",
    "prefill_tps",
    "decode_tps",
    "open_bytes",
    "prefill_bytes",
    "decode_bytes",
    "read_calls",
    "read_bytes",
    "vmhwm_bytes",
    "kv_bytes",
    "workspace_bound_bytes",
    "peak_payload_bytes",
)


def pair_order(pairs):
    if not 2 <= pairs <= 100 or pairs % 2:
        raise ValueError("--pairs must be even and in [2,100]")
    return ("AB", "BA") * (pairs // 2)


def stats(values):
    series = sorted(v for v in values if v is not None)
    n = len(series)
    return {
        "n": n,
        "p50": statistics.median(series) if n else None,
        "p95": series[math.ceil(0.95 * n) - 1] if n else None,
    }


def count(value, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError("invalid or missing measurement")
    return value


def rates(row, inputs, steps):
    prefill = count(row["prefill_ns"], 1)
    decode = row["decode_ns"]
    if steps == 1 and decode is not None:
        raise ValueError("one prediction has no decode phase")
    return {
        "prefill_tps": inputs * 1e9 / prefill,
        "decode_tps": (steps - 1) * 1e9 / count(decode, 1) if steps > 1 else None,
    }


def compare(reference, row):
    if reference["ids"] != row["ids"]:
        raise ValueError("ID mismatch: not a common history")
    if reference["logits_sha256"] != row["logits_sha256"]:
        raise ValueError("last logits differ from control")


def validate(row, cpu, mode, inputs, expected, vocab):
    if (row["cpu"], row["threads_before"], row["threads_after"], row["mode"]) != (cpu, 1, 1, mode):
        raise ValueError("unexpected affinity, thread count or sample order")
    if row["ids"] != expected:
        raise ValueError("ID mismatch with worker")
    logits = row.pop("logits")
    if len(logits) != vocab or any(
        count(bits) >= 2**32 or bits & 0x7F800000 == 0x7F800000 for bits in logits
    ):
        raise ValueError("invalid final logits")
    row["logits_sha256"] = hashlib.sha256(struct.pack(f"<{vocab}I", *logits)).hexdigest()
    row.update(rates(row, inputs, len(expected)))
    if count(row["request_ns"], 1) < row["prefill_ns"] + (row["decode_ns"] or 0):
        raise ValueError("inconsistent time boundaries")
    for key in ("open_ns", "open_bytes"):
        if mode == "cold":
            count(row[key], 1)
        elif row[key] is not None:
            raise ValueError("warm sample reopened the model")
    count(row["prefill_bytes"], 1)
    count(row["decode_bytes"], int(len(expected) > 1))
    count(row["vmhwm_bytes"], 1)
    if row["read_bytes"] is not None:
        count(row["read_bytes"])
    return row


def summary(rows, metrics=METRICS):
    result = {}
    for role in "AB":
        result[role] = {}
        for mode in ("cold", "warm"):
            subset = [r for r in rows if r["role"] == role and r["mode"] == mode]
            result[role][mode] = {key: stats(row[key] for row in subset) for key in metrics}
    return result


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def models(folder, quant, stories):
    """Reuse the independent controls; only the selected layout is resident on disk."""
    label = f"Q{quant}_K"
    packed, dense = folder / "packed.gguf", folder / "expanded.gguf"
    if stories is None:
        fixture = runpy.run_path(str(ROOT / "titan_native/tests/quant/models.py"))["fixture"]
        for path, kind in ((packed, "quant"), (dense, "dense")):
            path.write_bytes(fixture(kind, storage=quant + 8))
        return {"A": dense, "B": packed}, [([1, 259, 91], [260] * 256)]

    if stories.stat().st_size != 98357920 or digest(stories) != TRAINED:
        raise ValueError("requires pinned S17 TinyStories 15M GGUF")
    # These verification scripts import the local client but use only stdlib for conversion.
    sys.path.insert(0, str(ROOT))
    try:
        kit = runpy.run_path(str(ROOT / f"scripts/verify_titan_q{quant}k.py"))
    finally:
        sys.path.pop(0)
    if quant == 4:
        raw = kit["transform"](stories.read_bytes())
        pins = kit["PACKED"], kit["EXPANDED"]
    else:
        raw = kit["transform"](stories.read_bytes(), mixed=False)
        pins = kit["PINS"][label]
    for path, data, pin in zip((packed, dense), raw, pins, strict=True):
        if hashlib.sha256(data).hexdigest() != pin:
            raise ValueError(f"{label} fixture mismatch")
        path.write_bytes(data)
    expected = kit["CASES"][label] if quant == 2 else kit["CASES"]
    return {"A": dense, "B": packed}, [
        ([1, 9038], list(expected["Once"])),
        ([1, 450, 2217, 7826], list(expected["The little girl"])),
    ]


def checked(argv):
    return subprocess.check_output(argv, timeout=180, text=True)


def identify(build, worker=None, *, stock=False):
    build = build.resolve(strict=True)
    cache = {}
    for line in (build / "CMakeCache.txt").read_text().splitlines():
        if line.startswith(("CMAKE_", "GGML_")) and "=" in line:
            key, value = line.split("=", 1)
            cache[key.split(":")[0]] = value
    if cache["CMAKE_BUILD_TYPE"] != "Release":
        raise ValueError("use a clean native Release build")
    home = Path(cache["CMAKE_HOME_DIRECTORY"]).resolve(strict=True)
    binary = build / ("bin/nexus-engine" if stock else "nexus-titan")
    target = (worker or binary).resolve(strict=True)
    pin = digest(binary)
    if digest(target) != pin:
        raise ValueError("installed worker does not match the specified build")
    identity = {
        "checkout_head": checked(["git", "-C", home, "rev-parse", "HEAD"]).strip(),
        "native_tree": checked(["git", "-C", home, "rev-parse", "HEAD:./"]).strip(),
        "native_dirty": bool(checked(["git", "-C", home, "status", "--porcelain", "--", "."])),
        "worker": str(target),
        "worker_sha256": pin,
    }
    if stock:
        identity["ggml"] = {
            key: cache[key] for key in ("GGML_NATIVE", "GGML_AVX2", "GGML_AVX512", "GGML_VULKAN")
        }
    return target, identity, home, cache


def build_probe(build, worker, output):
    """Compile against the same Release archive closure as the native test_decoder target."""
    target, identity, home, cache = identify(build, worker)
    libs = (
        "titan_decoder titan_numeric titan_weights titan_catalog next_source "
        "next_execution next_manifest next_routing next_ledger next_scalar"
    )
    archives = [build / f"lib{name}.a" for name in libs.split()]
    flags = (
        "-std=c++23 -O3 -DNDEBUG -Wall -Wextra -Wpedantic -Wconversion "
        "-Wsign-conversion -Wshadow -Werror -fno-fast-math"
    )
    compiler = shutil.which("c++")
    if not compiler or not Path(compiler).samefile(cache["CMAKE_CXX_COMPILER"]):
        raise ValueError("use the compiler of the native build")
    checked([compiler, *flags.split(), "-I", home / "include", HERE / "probe.cpp", *archives, "-o", output])
    identity.update(
        {
            "probe_sha256": digest(output),
            "archives_sha256": {file.name: digest(file) for file in archives},
            "compiler": checked([compiler, "--version"]).splitlines()[0],
            "flags": flags,
        }
    )
    return {"probe": output, "worker": target, "identity": identity}


def preflight(binary, path, ids, steps, known):
    """Use the uninstrumented user-facing executable for every measured input."""
    command = [binary, "--decode-ids", path, "--ids", ",".join(map(str, ids)), "--steps", str(steps)]
    row = json.loads(checked(command))
    if (
        row["event"] != "decoded"
        or row["protocol"] != "titan-ids/1"
        or row["backend"] != "cpu"
        or row["input_tokens"] != len(ids)
        or row["steps"] != steps
        or row["live_payload_bytes"] != 0
        or len(row["ids"]) != steps
        or row["ids"][: len(known)] != known[:steps]
    ):
        raise ValueError("worker disagrees with pinned ID workload")
    return row


def run_case(args, engines, files, quant, ids, known):
    info = {role: {"sha256": digest(f), "bytes": f.stat().st_size} for role, f in files.items()}
    controls = {
        role: preflight(engines[role]["worker"], files[role], ids, args.steps, known) for role in "AB"
    }
    if any(controls["A"][key] != controls["B"][key] for key in ("ids", "vocab", "kv_bytes")):
        raise ValueError("incompatible model outputs")
    rows = []
    for pair, order in enumerate(pair_order(args.pairs), 1):
        for role in order:
            control = controls[role]
            argv = [
                engines[role]["probe"],
                files[role],
                str(args.window_bytes),
                str(args.steps),
                *map(str, ids),
            ]
            lines = checked(argv).splitlines()
            for mode, line in zip(("cold", "warm"), lines, strict=True):
                row = validate(json.loads(line), args.cpu, mode, len(ids), control["ids"], control["vocab"])
                if rows:
                    compare(rows[0], row)
                if (
                    row["kv_bytes"] != control["kv_bytes"]
                    or row["workspace_bound_bytes"] != control["workspace_bound_bytes"]
                    or not 0 < row["peak_payload_bytes"] <= args.window_bytes
                ):
                    raise ValueError("worker/probe memory accounting mismatch")
                rows.append(dict(row, role=role, pair=pair, order=order))
    for role, path in files.items():
        if digest(path) != info[role]["sha256"]:
            raise ValueError("model changed during benchmark")
    return {
        "layout": f"Q{quant}_K",
        "models": info,
        "input_ids": ids,
        "quality": {
            "ids": rows[0]["ids"],
            "pinned_prefix_tokens": min(args.steps, len(known)),
            "last_logits": controls["A"]["vocab"],
            "logits_sha256": rows[0]["logits_sha256"],
        },
        "rows": rows,
        "summary": summary(rows),
    }


def benchmark(args, folder):
    a = b = build_probe(args.build, args.worker, folder / "probe-B")
    if args.baseline_build:
        a = build_probe(args.baseline_build, args.baseline_worker, folder / "probe-A")
    engines = {"A": a, "B": b}
    cases = []
    for quant in [args.quant] if args.quant else range(2, 7):
        files, prompts = models(folder, quant, args.stories15m)
        if args.baseline_build:
            files["A"] = files["B"]
        for ids, known in prompts:
            cases.append(run_case(args, engines, files, quant, ids, known))
    for entry in engines.values():
        for key in ("worker", "probe"):
            if digest(entry[key]) != entry["identity"][key + "_sha256"]:
                raise ValueError(f"{key} changed during benchmark")
    return {
        "protocol": "nexus-engine-cpu/1",
        "axis": "same_gguf_two_builds" if args.baseline_build else "expanded_vs_packed",
        "fixture": "TinyStories-15M" if args.stories15m else "synthetic",
        "source_sha256": TRAINED if args.stories15m else digest(ROOT / "titan_native/tests/quant/models.py"),
        "utc": datetime.now(timezone.utc).isoformat(),
        "host": {
            "kernel": platform.release(),
            "architecture": platform.machine(),
            "cpu_name": next(
                (
                    line.split(":", 1)[1].strip()
                    for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if line.startswith("model name")
                ),
                None,
            ),
            "python": platform.python_version(),
        },
        "cpu": args.cpu,
        "pairs": args.pairs,
        "steps": args.steps,
        "window_bytes": args.window_bytes,
        "builds": {role: entry["identity"] for role, entry in engines.items()},
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--build", required=True, type=Path, help="trusted CMake Release directory")
    parser.add_argument("--worker", type=Path, help="optional installed copy of build/nexus-titan")
    parser.add_argument("--baseline-build", type=Path, help="switch A to a second build on identical GGUF")
    parser.add_argument("--baseline-worker", type=Path)
    parser.add_argument("--stories15m", type=Path, help="local pinned S17 GGUF instead of synthetic weights")
    parser.add_argument("--quant", type=int, choices=range(2, 7), help="one K layout (default: all five)")
    parser.add_argument("--pairs", type=int, default=4, help="even number of AB/BA pairs per input")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--window-bytes", type=int, default=1 << 20)
    parser.add_argument("--cpu", type=int, help="logical CPU (default: first allowed)")
    parser.add_argument("--out", type=Path, help="new JSON file (default: stdout)")
    args = parser.parse_args()
    if not __debug__ or sys.platform != "linux" or platform.machine() != "x86_64":
        parser.error("requires Linux x86-64 and Python assertions")
    if args.baseline_worker and not args.baseline_build:
        parser.error("--baseline-worker requires --baseline-build")
    if not 1 <= args.window_bytes <= 64 << 20 or not 1 <= args.steps <= 256:
        parser.error("window must be in [1,67108864] bytes and steps in [1,256]")
    if args.out and args.out.exists():
        parser.error("--out must be a new file")
    allowed = os.sched_getaffinity(0)
    if args.cpu is None:
        args.cpu = min(allowed)
    if args.cpu not in allowed:
        parser.error("CPU is outside the current affinity mask")
    pair_order(args.pairs)
    try:
        # Worker and probe inherit the same mask. Do not change settings system-wide.
        os.sched_setaffinity(0, {args.cpu})
        with tempfile.TemporaryDirectory(prefix="engine-cpu-") as tmp:
            report = benchmark(args, Path(tmp))
    finally:
        os.sched_setaffinity(0, allowed)
    payload = json.dumps(report, indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x", encoding="utf-8") as file:
            print(payload, file=file)
    else:
        print(payload)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as error:
        raise SystemExit(f"engine_cpu: {error}") from error
