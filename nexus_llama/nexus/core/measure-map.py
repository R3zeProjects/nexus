"""Fresh-process strict Nexus GGUF I/O and memory comparison. Python 3.10+, no deps."""

from __future__ import annotations

import argparse
import ctypes as C
import hashlib
import json
import mmap
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

MIB = 2**20
QWEN4 = "f1fc07294c87a4e72da469a3f390960d71e7425824d47249b3b1ac007c4e9319"
PROMPT = "The traveler stepped out of the train and saw a"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * MIB), b""):
            digest.update(chunk)
    return digest.hexdigest()


def linux_snapshot(pid):
    proc = Path("/proc") / str(pid)
    faults = (proc / "stat").read_text().rsplit(")", 1)[1].split()
    mem = {}
    for line in (proc / "status").read_text().splitlines():
        key, val = line.split(":", 1)
        if key in {"RssAnon", "RssFile", "VmRSS", "VmHWM", "VmSwap"}:
            mem[key] = int(val.split()[0]) * 1024
    io = dict(line.split(":", 1) for line in (proc / "io").read_text().splitlines())
    return {
        "working": mem["VmRSS"],
        "peak_working": mem["VmHWM"],
        "rss_anon": mem.get("RssAnon"),
        "rss_file": mem.get("RssFile"),
        "private_commit": None,
        "peak_private_commit": None,
        "sampled_swap": mem.get("VmSwap"),
        "minor_faults": int(faults[7]),
        "major_faults": int(faults[9]),
        "process_storage_read": int(io["read_bytes"]),
    }


def windows_snapshot(proc):
    from ctypes import wintypes as W

    class Memory(C.Structure):
        _fields_ = [("cb", W.DWORD), ("faults", W.DWORD)] + [
            (key, C.c_size_t)
            for key in [
                "peak_working",
                "working",
                "peak_paged",
                "paged",
                "peak_nonpaged",
                "nonpaged",
                "commit",
                "peak_commit",
                "private",
            ]
        ]

    class IO(C.Structure):
        _fields_ = [
            (name, C.c_ulonglong)
            for name in [
                "read_ops",
                "write_ops",
                "other_ops",
                "read_bytes",
                "write_bytes",
                "other_bytes",
            ]
        ]

    sample = Memory()
    sample.cb = C.sizeof(Memory)
    io = IO()
    handle = W.HANDLE(int(proc._handle))  # live Popen process, no extra privileges
    get = C.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
    get.argtypes = [W.HANDLE, C.POINTER(Memory), W.DWORD]
    get.restype = W.BOOL
    counters = C.WinDLL("kernel32", use_last_error=True).GetProcessIoCounters
    counters.argtypes = [W.HANDLE, C.POINTER(IO)]
    counters.restype = W.BOOL
    if not get(handle, C.byref(sample), sample.cb) or not counters(handle, C.byref(io)):
        raise C.WinError(C.get_last_error())
    return {
        "working": sample.working,
        "peak_working": sample.peak_working,
        "private_commit": sample.private,
        "peak_private_commit": sample.peak_commit,
        "page_faults_total": sample.faults,
        "io_read_transfer": io.read_bytes,
        "sampled_swap": None,
        "major_faults": None,
        "process_storage_read": None,
    }


def resident(path):
    """Linux only: measure current file-cache coverage; don't read its contents."""
    pages = (path.stat().st_size + mmap.PAGESIZE - 1) // mmap.PAGESIZE
    vec = (C.c_ubyte * pages)()
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY) as mm:
        fn = C.CDLL(None, use_errno=True).mincore
        fn.argtypes = [C.c_void_p, C.c_size_t, C.POINTER(C.c_ubyte)]
        fn.restype = C.c_int
        if fn(C.addressof(C.c_char.from_buffer(mm)), len(mm), vec):
            raise OSError(C.get_errno(), "mincore")
    return sum(int(x) & 1 for x in vec) / pages


def run(args, path, mode, cycle):
    worker = args.engine.resolve()
    options = [
        "--auto",
        "--model",
        str(path.resolve()),
        "--keep-weights",
        "--ctx",
        str(args.ctx),
        "--threads",
        str(args.threads),
        "--threads-batch",
        str(args.threads),
        "--working-mib",
        str(args.working_mib),
        "--ram-reserve-mib",
        str(args.reserve_mib),
        "--no-reuse",
        "--answers-mib",
        "0",
        "--snapshots-mib",
        "0",
    ]
    if mode != "before":
        options.extend(["--map-policy", "legacy" if mode == "legacy" else "demand"])
        if mode == "views":
            options.extend(["--expert-window-mib", str(args.window_mib)])
    else:
        worker = args.before.resolve()
    if args.kv_pages and mode != "before":
        options.extend(["--kv-pages", args.kv_pages])
    env = os.environ.copy()
    if os.name != "nt":
        env["LD_LIBRARY_PATH"] = (
            str(worker.parent) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
        )
    if args.cold_copy:
        # Only a private temp-file copy, never the source or global cache.
        with path.open("rb") as f:
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    coverage = resident(path) if sys.platform.startswith("linux") else None
    if args.cold_copy and coverage > 0.001:
        raise RuntimeError(f"private copy not cache-cold: {coverage:.1%} resident")
    record = {"arm": mode, "cycle": cycle, "file_cache_fraction_before": coverage}
    start = time.perf_counter()
    p = subprocess.Popen(
        [str(worker), *options],
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
    )
    timeout = threading.Timer(args.timeout, p.kill)
    timeout.daemon = True
    timeout.start()

    def sample():
        return windows_snapshot(p) if os.name == "nt" else linux_snapshot(p.pid)

    def recv(event, message=None):
        if message is not None:
            p.stdin.write(json.dumps(message) + "\n")
            p.stdin.flush()
        line = p.stdout.readline()
        if not line:
            raise RuntimeError(
                f"{mode}: no {event}, worker exit or timeout ({p.poll()})"
            )
        response = json.loads(line)
        if response["event"] != event:
            raise RuntimeError(
                f"{mode}: expected {event}, got {response.get('reason')}"
            )
        return response

    try:
        ready = recv("ready")
        record["launch_to_ready_ms"] = 1000 * (time.perf_counter() - start)
        record["startup_ms"] = ready["startup_ms"]
        record["ready"] = sample()
        record["backend"] = ready["backend"]
        record["isa"] = ready["selection"]["cpu_kernel_build"]
        record["architecture"] = ready["selection"]["architecture"]
        record["map_policy"] = ready.get("map_policy")
        record["kv_pages"] = ready.get("kv_pages")
        if (
            ready["weight_only"] != "fused"
            or ready["repack"]
            or ready["backend"] != "CPU"
            or ready["requested_k_cache"] != "f32"
            or ready["requested_v_cache"] != "f32"
            or ready["threads"] != args.threads
            or ready["threads_batch"] != args.threads
            or ready["n_ctx"] != args.ctx
        ):
            raise ValueError("unmatched strict run")
        request = {
            "op": "generate",
            "prompt": PROMPT,
            "max_tokens": args.tokens,
            "chat": False,
            "cache": False,
            "reuse": False,
            "reset": True,
            "timeout_ms": args.timeout * 1000,
        }
        sent = time.perf_counter()
        out = recv("result", request)
        record["wall_to_response_ms"] = 1000 * (time.perf_counter() - start)
        if (
            out["generator_calls"] != 1
            or out["reused_tokens"]
            or out["hits"]
            or out["draft_tokens"]
            or out["generated_tokens"] < 2
            or out["generated_tokens"] != len(out["token_ids"])
            or out["prompt_tokens_evaluated"] != out["input_tokens"]
            or out["decode_forward_calls"] != out["generated_tokens"] - 1
        ):
            raise ValueError("not a fresh, single-stream decode")
        record["result"] = sample()
        record["ttft_ms"] = out["ttft_ms"]
        record["launch_plus_ttft_ms"] = 1000 * (sent - start) + out["ttft_ms"]
        record["decode_tps"] = (out["generated_tokens"] - 1) * 1000 / out["decode_ms"]
        for key in (
            "elapsed_ms",
            "decode_ms",
            "input_tokens",
            "generated_tokens",
            "finish_reason",
            "token_ids",
            "decode_forward_calls",
            "prompt_tokens_evaluated",
        ):
            record[key] = out[key]
        status = recv("status", {"op": "status"})
        use = status["weight_usage"]
        for kind in ("dense", "routed"):
            if use[kind]["scheduled"] != use[kind]["entered"]:
                raise ValueError("incomplete product accounting")
        if use["completed_graph_discrepancies"] or not all(
            set(status["observed_cache"][k]) == {"f32"} for k in ("k", "v")
        ):
            raise ValueError("graph discrepancy or cache format")
        record["routed"] = use["routed_products"]
        record["expert_views"] = v = status.get("expert_views")
        if mode == "views" and not (
            v
            and v["calls"] == record["routed"] > 0
            and not v["failures"]
            and v["peak_bytes"] <= v["limit_bytes"] == args.window_mib * MIB
            and v["selected"] == v["opened"] + v["hits"]
            and v["live_views"] == v["opened"] - v["evicted"]
        ):
            raise ValueError("expert view accounting")
        if mode != "views" and v:
            raise ValueError("unexpected views")
        record["peak_working"] = max(
            status["peak_working_bytes"], sample()["peak_working"]
        )
        if args.working_mib and record["peak_working"] > args.working_mib * MIB:
            raise ValueError("measured peak working set above requested cap")
        p.stdin.write('{"op":"quit"}\n')
        p.stdin.flush()
        if p.wait(timeout=20):
            raise RuntimeError(f"worker exit {p.returncode}")
    finally:
        timeout.cancel()
        if p.poll() is None:
            p.kill()
            p.wait()
        p.stdin.close()
        p.stdout.close()
    return record


def summarize(rows):
    out = {}
    for arm in sorted({r["arm"] for r in rows}):
        rr = [r for r in rows if r["arm"] == arm]
        field = lambda r, k: r.get(k) if k in r else r["result"].get(k)
        stats = {
            "runs": len(rr),
            "max_peak_working": max(r["peak_working"] for r in rr),
        }
        for key in (
            "launch_to_ready_ms",
            "ttft_ms",
            "launch_plus_ttft_ms",
            "wall_to_response_ms",
            "decode_tps",
            "peak_working",
            "peak_private_commit",
            "rss_anon",
            "rss_file",
            "minor_faults",
            "major_faults",
            "sampled_swap",
            "process_storage_read",
            "io_read_transfer",
            "page_faults_total",
            "file_cache_fraction_before",
        ):
            values = [field(r, key) for r in rr]
            stats[key] = None if None in values else statistics.median(values)
        for key in (
            "working",
            "peak_working",
            "private_commit",
            "rss_file",
            "process_storage_read",
        ):
            values = [r["ready"].get(key) for r in rr]
            stats["ready_" + key] = (
                None if None in values else statistics.median(values)
            )
        out[arm] = stats
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--engine", required=True, type=Path)
    parser.add_argument("--before", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--modes", default="legacy,demand,views")
    parser.add_argument("--window-mib", type=int, default=128)
    parser.add_argument("--ctx", type=int, default=2048)
    parser.add_argument("--cycles", type=int, default=1)
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--working-mib", type=int, default=0)
    parser.add_argument("--reserve-mib", type=int, default=0)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--kv-pages", choices=["demand", "eager", "auto"])
    parser.add_argument("--sha256")
    parser.add_argument(
        "--cold-copy",
        action="store_true",
        help="Linux only: file-cache-cold private copy",
    )
    args = parser.parse_args()
    modes = args.modes.split(",")
    if (
        args.output.exists()
        or set(modes) - {"legacy", "demand", "views", "before"}
        or len(modes) != len(set(modes))
        or ("before" in modes and not args.before)
        or not 1 <= args.cycles <= 12
        or not 2 <= args.tokens <= 4096
        or not 1 <= args.threads <= 512
        or not 1 <= args.timeout <= 86400
        or not 1 <= args.window_mib <= 1048576
        or args.cold_copy
        and not sys.platform.startswith("linux")
        or os.name != "nt"
        and not sys.platform.startswith("linux")
    ):
        parser.error("check modes, bounds, OS, --before path or existing output")

    def stat(path):
        s = path.stat()
        return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns

    original = stat(args.model)
    required = args.sha256
    if original[2] == 40877348704:
        required = QWEN4
    order = modes + list(reversed(modes)) if len(modes) > 1 else modes
    result = {
        "scope": "strict CPU GGUF maps, fresh process; not stock llama.cpp, target GPU or a physical RAM limit",
        "notes": [
            "All sizes bytes. Windows PrivateUsage and PeakPagefileUsage are commit, not RSS or swap.",
            "Linux anon RSS is not private commit. VmSwap is sampled, not an assurance of zero paging.",
            "Windows process IO transfer includes non-storage IO and may omit mapped reads; faults include soft.",
            "Linux process read_bytes is not a hardware SSD counter. Host cache is not charged to view limit.",
            "Launch plus TTFT includes pre-dispatch observation overhead, TTFT comes from first token in worker.",
        ],
        "cache_protocol": "private Linux copy, fadvise, mincore <=0.1% resident"
        if args.cold_copy
        else "uncontrolled OS cache, no model hashing before measurements",
        "os": platform.platform(),
        "isa": platform.machine(),
        "prompt": PROMPT,
        "order_per_cycle": order,
        "ctx": args.ctx,
        "threads": args.threads,
        "window_mib": args.window_mib,
        "tokens": args.tokens,
        "working_mib": args.working_mib,
        "reserve_mib": args.reserve_mib,
        "kv_pages": args.kv_pages,
        "model_bytes": original[2],
        "model": args.model.name,
        "rows": [],
    }
    # /tmp may be a tmpfs with no block-backed pages to evict.
    with tempfile.TemporaryDirectory(
        prefix="nx-map-", dir=args.output.parent if args.cold_copy else None
    ) as tmp:
        path = args.model
        if args.cold_copy:
            path = Path(tmp) / "copy.gguf"
            with args.model.open("rb") as src, path.open("xb") as dst:
                shutil.copyfileobj(src, dst, 4 * MIB)
                dst.flush()
                os.fsync(dst.fileno())
        for cycle in range(args.cycles):
            for mode in order:
                row = run(args, path, mode, cycle)
                result["rows"].append(row)
                print(
                    mode,
                    round(row["launch_to_ready_ms"]),
                    round(row["launch_plus_ttft_ms"]),
                    round(row["decode_tps"], 2),
                    round(row["peak_working"] / MIB, 1),
                    flush=True,
                )
        result["sha256"] = sha(path)
    if (
        stat(args.model) != original
        or (required and result["sha256"] != required.lower())
        or (args.cold_copy and sha(args.model) != result["sha256"])
    ):
        raise RuntimeError("model identity mismatch")
    result["runtime"] = {}
    for name, file in (("engine", args.engine), ("before", args.before)):
        if file:
            folder = file.resolve().parent
            files = [file] + [
                x
                for x in folder.iterdir()
                if x.is_file()
                and not x.is_symlink()
                and (x.name.endswith(".dll") or ".so" in x.name)
                and ("ggml" in x.name or "llama" in x.name)
            ]
            result["runtime"][name] = {x.name: sha(x) for x in sorted(files)}
    result["same_ids_inputs_stops_isa"] = (
        len(
            {
                (
                    tuple(r["token_ids"]),
                    r["input_tokens"],
                    r["finish_reason"],
                    r["isa"],
                    r["architecture"],
                )
                for r in result["rows"]
            }
        )
        == 1
    )
    result["summary_medians"] = summarize(result["rows"])
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")
    if not result["same_ids_inputs_stops_isa"]:
        raise RuntimeError("mismatch; do not score this comparison")


if __name__ == "__main__":
    main()
