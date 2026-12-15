"""Paired CPU diagnostics for the standalone S17–S21 decoder; no network or new engine backend."""

from __future__ import annotations

import hashlib
import json
import math
import runpy
import shutil
import statistics
import struct
import subprocess
import sys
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


def summary(rows):
    result = {}
    for role in "AB":
        result[role] = {}
        for mode in ("cold", "warm"):
            subset = [r for r in rows if r["role"] == role and r["mode"] == mode]
            result[role][mode] = {key: stats(row[key] for row in subset) for key in METRICS}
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


def build_probe(build, worker, output):
    """Compile against the same Release archive closure as the native test_decoder target."""
    build = build.resolve(strict=True)
    cache = {}
    for line in (build / "CMakeCache.txt").read_text().splitlines():
        if line.startswith("CMAKE_") and "=" in line:
            key, value = line.split("=", 1)
            cache[key.split(":")[0]] = value
    if cache["CMAKE_BUILD_TYPE"] != "Release":
        raise ValueError("use a clean native Release build")
    home = Path(cache["CMAKE_HOME_DIRECTORY"]).resolve(strict=True)
    binary = build / "nexus-titan"
    target = (worker or binary).resolve(strict=True)
    pin = digest(binary)
    if digest(target) != pin:
        raise ValueError("installed worker does not match the specified build")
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
    identity = {
        "checkout_head": checked(["git", "-C", home, "rev-parse", "HEAD"]).strip(),
        "native_tree": checked(["git", "-C", home, "rev-parse", "HEAD:./"]).strip(),
        "native_dirty": bool(checked(["git", "-C", home, "status", "--porcelain", "--", "."])),
        "worker": str(target),
        "worker_sha256": pin,
        "probe_sha256": digest(output),
        "archives_sha256": {file.name: digest(file) for file in archives},
        "compiler": checked([compiler, "--version"]).splitlines()[0],
        "flags": flags,
    }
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
