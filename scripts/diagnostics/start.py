"""Nexus Anchor: build, inspect, verify and run an original local GGUF."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from nexus_simple import EngineError, NativeConfig, NexusSession
from nexus_simple.cpu_isa import SUPPORTED_BUILD_ISAS, cmake_flags_for_isa
from nexus_simple.native_engine import check_strict_ready, strict_cpu_plan

ROOT = Path(__file__).resolve().parent
DEFAULT_BUILD = ROOT / "build-flow"
# context, batch, microbatch, output event capacity; no changes to precision.
PROFILES = {"compact": (512, 16, 16, 8), "balanced": (2048, 64, 32, 32), "long": (4096, 128, 64, 64)}
MODES = ("0", "1", "2", "3", "4", "auto")


def emit(obj, *, info=False):
    print(json.dumps(obj, ensure_ascii=False), file=sys.stderr if info else sys.stdout, flush=True)


def worker_path(directory, explicit=None):
    if explicit is not None:
        worker = explicit.expanduser().resolve()
        if not worker.is_file():
            raise ValueError(f"Worker not found: {worker}")
        return worker
    names = ("nexus-engine-titan.exe", "nexus-engine.exe") if os.name == "nt" else ("nexus-engine-titan", "nexus-engine")
    out = directory.resolve() / "bin"
    roots = [out / "Release", out, ROOT / "bin"]
    if os.name == "nt":
        roots.extend([Path(r"C:\titan-win-vulkan\bin"), Path(r"C:\titan-win-avx2\bin")])
    for base in roots:
        for name in names:
            path = base / name
            if path.is_file():
                return path
    raise ValueError("Build first with 'python start.py build', run '.\\install.ps1', or pass --worker PATH")


def _windows_msvc_env() -> dict[str, str] | None:
    """Resolve MSVC x64 + Ninja environment on Windows (handles non-ASCII VS install paths)."""
    if os.name != "nt" or not shutil.which("ninja"):
        return None
    if shutil.which("cl"):
        env = dict(os.environ)
        env.setdefault("CMAKE_GENERATOR", "Ninja")
        return env
    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / (
        r"Microsoft Visual Studio\Installer\vswhere.exe"
    )
    if not vswhere.is_file():
        return None
    try:
        raw_install = subprocess.check_output(
            [str(vswhere), "-utf8", "-all", "-products", "*", "-latest", "-property", "installationPath"],
            timeout=10,
        )
        install = raw_install.decode("utf-8", errors="replace").strip()
    except (OSError, subprocess.SubprocessError):
        return None
    vcvars = Path(install) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
    if not install or not vcvars.is_file():
        return None
    raw_env = subprocess.check_output(
        f'cmd.exe /c "chcp 65001 >nul && call "{vcvars}" >nul && set"',
        timeout=30,
    )
    raw = raw_env.decode("utf-8", errors="replace")
    env = dict(os.environ)
    for line in raw.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            if k:
                env[k] = v
    env["CMAKE_GENERATOR"] = "Ninja"
    return env


def build(args):
    build_dir = args.build_dir.resolve()
    if not 1 <= args.jobs <= 128:
        raise ValueError("--jobs must be 1..128")
    if build_dir in (ROOT, ROOT / "nexus_llama"):
        raise ValueError("Select a separate build directory")
    isa = getattr(args, "isa", "auto")
    titan_cpu = getattr(args, "titan_cpu", False)
    if titan_cpu:
        from nexus_simple._titan_isa import build_flags

        isa_flags = [*build_flags(isa, skip_tests=getattr(args, "skip_tests", False)),
                     "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON"]
    else:
        isa_flags = cmake_flags_for_isa(isa)
    gpu = getattr(args, "gpu", "off")
    if gpu not in ("off", "vulkan", "cuda"):
        raise ValueError("--gpu must be off, vulkan or cuda")
    configure = [
        "cmake",
        "-S",
        str(ROOT / "nexus_llama"),
        "-B",
        str(build_dir),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DBUILD_SHARED_LIBS=OFF",
        *isa_flags,
        "-DGGML_VULKAN=" + ("ON" if gpu == "vulkan" else "OFF"),
        "-DGGML_CUDA=" + ("ON" if gpu == "cuda" else "OFF"),
        "-DLLAMA_NEXUS=ON",
        "-DLLAMA_NEXUS_CORE=ON",
        "-DNEXUS_BUILD_TESTS=ON",
        "-DNEXUS_TITAN_CPU=" + ("ON" if titan_cpu else "OFF"),
    ]
    if titan_cpu and gpu != "off":
        configure.append("-DNEXUS_TITAN_GPU=ON")
    build_env = None
    if os.name == "nt":
        build_env = _windows_msvc_env()
        if build_env is not None:
            configure += ["-G", "Ninja"]
            if gpu == "vulkan" and not build_env.get("VULKAN_SDK"):
                vk_root = Path(r"C:\VulkanSDK")
                if vk_root.is_dir():
                    versions = sorted((p for p in vk_root.iterdir() if p.is_dir()), reverse=True)
                    if versions:
                        sdk = versions[0]
                        build_env["VULKAN_SDK"] = str(sdk)
                        vk_bin = str(sdk / "Bin")
                        path_key = "PATH" if "PATH" in build_env else "Path"
                        build_env[path_key] = vk_bin + os.pathsep + build_env.get(path_key, "")
    elif shutil.which("ninja"):
        configure += ["-G", "Ninja"]
    subprocess.run(configure, check=True, env=build_env)
    subprocess.run(["cmake", "--build", str(build_dir), "--config", "Release",
                    "--parallel", str(args.jobs)], check=True, env=build_env)
    if not getattr(args, "skip_tests", False):
        subprocess.run(["ctest", "--test-dir", str(build_dir), "-C", "Release",
                        "--output-on-failure", "--no-tests=error"], check=True, env=build_env)
    label = "Built (build-only)" if titan_cpu and getattr(args, "skip_tests", False) else "Ready"
    print(f"{label} ({isa}):", worker_path(build_dir))
    if titan_cpu:
        titan_name = "nexus-engine-titan.exe" if os.name == "nt" else "nexus-engine-titan"
        candidate = worker_path(build_dir, build_dir / "bin" / titan_name)
        tag = f"Titan ({gpu.upper()}, opt in with --worker):" if gpu != "off" else "Titan CPU (opt in with --worker):"
        print(tag, candidate)


def mode(value):
    if value not in MODES:
        raise ValueError("Flow must be 0, 1, 2, 3, 4 or auto")
    return value if value == "auto" else int(value)


def _default_threads() -> tuple[int, int]:
    """Return (decode_threads, prefill_threads): physical cores for decode, logical CPUs for prefill."""
    logical = max(1, os.cpu_count() or 1)
    physical = logical // 2 if logical >= 8 else logical
    if os.name == "nt" and logical >= 4:
        try:
            import ctypes

            k32 = ctypes.windll.kernel32
            relation_core = 0
            size = ctypes.c_ulong(0)
            k32.GetLogicalProcessorInformationEx(relation_core, None, ctypes.byref(size))
            if size.value > 0:
                buf = (ctypes.c_byte * size.value)()
                if k32.GetLogicalProcessorInformationEx(relation_core, buf, ctypes.byref(size)):
                    count = 0
                    offset = 0
                    while offset + 8 <= size.value:
                        rec_size = int.from_bytes(bytes(buf[offset + 4 : offset + 8]), "little")
                        if rec_size <= 0:
                            break
                        count += 1
                        offset += rec_size
                    if 1 <= count <= logical:
                        physical = count
        except (AttributeError, OSError):
            pass
    return max(1, min(physical, 512)), max(1, min(logical, 512))


def detect_gpu_budget(worker: Path, explicit_device: str | None = None, reserve_mib: int = 2048) -> tuple[str, int]:
    """Query worker --list-devices and pick a GPU device + safe VRAM budget in MiB."""
    proc = subprocess.run([str(worker), "--list-devices"], capture_output=True, text=True, timeout=30, check=True)
    devices = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if payload.get("event") == "devices" and isinstance(payload.get("devices"), list):
            devices = payload["devices"]
            break
    gpus = [d for d in devices if d.get("backend") in ("Vulkan", "CUDA") and int(d.get("free") or 0) > 0]
    if explicit_device:
        gpus = [d for d in gpus if d.get("name") == explicit_device]
    if not gpus:
        raise ValueError(f"No GPU device available in {worker.name}" + (f" matching {explicit_device}" if explicit_device else ""))
    best = max(gpus, key=lambda d: int(d.get("free") or 0))
    free_mib = int(best["free"]) // (1024 * 1024)
    if free_mib <= 512:
        raise ValueError(f"GPU {best['name']} has too little free VRAM ({free_mib} MiB)")
    budget = max(512, free_mib - reserve_mib)
    return str(best["name"]), budget


def make_config(args):
    ctx, batch, micro, events = PROFILES[args.profile]
    ctx = args.context if args.context is not None else ctx
    fast = bool(getattr(args, "fast", False))
    gpu_mib = int(getattr(args, "gpu_mib", 0) or 0)
    gpu_auto = bool(getattr(args, "gpu_auto", False))
    device = getattr(args, "device", None)
    gpu_requested = gpu_mib > 0 or gpu_auto
    if args.batch is not None:
        batch = args.batch
    elif fast and gpu_requested and getattr(args, "cmd", "") == "chat":
        batch = min(ctx, 512)
    else:
        batch = min(ctx, batch)
    if args.ubatch is not None:
        micro = args.ubatch
    elif fast and gpu_requested and getattr(args, "cmd", "") == "chat":
        micro = min(batch, 512)
    else:
        micro = min(batch, micro)
    events = args.events if args.events is not None else events
    if not 64 <= ctx <= 1048576 or not 1 <= micro <= batch <= min(ctx, 65536):
        raise ValueError("Need 64..1048576 context and 1 <= ubatch <= batch <= min(65536, context)")
    if any(not 0 <= v <= 1048576 for v in (args.working_mib, args.reserve_mib, args.expert_window_mib, args.dense_window_mib)):
        raise ValueError("Memory limits must be 0..1048576 MiB")
    default_decode, default_prefill = _default_threads()
    if args.threads is None:
        threads = default_decode
        threads_batch = args.threads_batch if args.threads_batch is not None else default_prefill
    else:
        threads = args.threads
        threads_batch = args.threads_batch if args.threads_batch is not None else args.threads
    if not 1 <= threads <= 512 or not 1 <= threads_batch <= 512 or not 1 <= args.timeout <= 86400:
        raise ValueError("Need 1..512 threads and 1..86400 seconds timeout")
    if hasattr(args, "max_tokens") and not 1 <= args.max_tokens < ctx:
        raise ValueError("--max-tokens must be positive and below --context")
    vk_tile_head = bool(getattr(args, "vk_tile_head", False))
    if not 0 <= gpu_mib <= 1048576:
        raise ValueError("--gpu-mib must be 0..1048576")
    model = args.model.expanduser().resolve()
    if not model.is_file():
        raise ValueError(f"GGUF file not found: {model}")
    worker = worker_path(args.build_dir, args.worker)
    qwen4_preset = getattr(args, "qwen4_preset", None)
    if qwen4_preset:
        from nexus_simple.dynamic_context import plan_dynamic_ram_cap_mib

        explicit_ram_cap = getattr(args, "ram_cap_mib", 0)
        mode_name = "chat" if getattr(args, "cmd", "") == "chat" else "ask"
        eff_ram_cap = int(explicit_ram_cap) if explicit_ram_cap else plan_dynamic_ram_cap_mib(mode=mode_name)
        return NativeConfig.for_qwen4_budget(
            worker,
            model,
            preset=qwen4_preset,
            vram_mib=gpu_mib if gpu_mib > 0 else None,
            ram_cap_mib=eff_ram_cap,
            context=ctx,
            threads=threads,
            device=device or "Vulkan0",
            request_timeout=args.timeout,
            reuse=bool(args.reuse or getattr(args, "cmd", "") == "chat"),
        )
    if gpu_auto and gpu_mib == 0:
        device, gpu_mib = detect_gpu_budget(worker, explicit_device=device)
    weight_only = args.weight_only if args.weight_only is not None else ("off" if (fast or gpu_mib > 0) else "fused")
    if args.repack is not None:
        repack = args.repack
    else:
        repack = False
    verify_window = (
        args.verify_window
        if args.verify_window is not None
        else (4 if fast and weight_only == "off" and gpu_mib == 0 else 0)
    )
    draft_min = args.draft_min if args.draft_min is not None else 4
    decode_policy = args.decode_policy
    if fast and weight_only == "fused" and decode_policy == "legacy":
        decode_policy = "bands"
    reuse = bool(args.reuse or (fast and getattr(args, "cmd", "") == "chat"))
    prefill_ring = 0 if weight_only == "off" else mode(args.flow)
    kv_pages = "auto" if weight_only == "off" else "demand"
    map_policy = "auto" if weight_only == "off" else "demand"
    graph_top1 = gpu_mib > 0
    return NativeConfig.for_model(
        worker, model, weight_only=weight_only,
        repack=repack, verify_window=verify_window, draft_min=draft_min,
        gpu_mib=gpu_mib, device=device, vk_tile_head=vk_tile_head, graph_top1=graph_top1,
        context=ctx, batch=batch, ubatch=micro, threads=threads, threads_batch=threads_batch,
        dense_window_mib=args.dense_window_mib, dense_policy=args.dense_policy,
        decode_policy=decode_policy, residual=args.residual, prefill_ring=prefill_ring, stream_queue=events,
        reuse=reuse, snapshots_mib=0, answers_mib=0,
        map_policy=map_policy, kv_pages=kv_pages, telemetry=False, request_timeout=args.timeout,
        working_mib=args.working_mib, ram_reserve_mib=args.reserve_mib, expert_window_mib=args.expert_window_mib,
        split_experts=bool(getattr(args, "split_experts", False)),
        experts_active=int(getattr(args, "experts_active", 0) or 0),
        experts_active_mid=int(getattr(args, "experts_active_mid", 0) or 0),
        ram_cap_mib=int(getattr(args, "ram_cap_mib", 0) or 0),
    )


def inspect(cfg):
    if cfg.weight_only == "off":
        plan = cfg.diagnose()
        if plan.get("backend") not in ("CPU", "Vulkan", "CUDA"):
            raise EngineError("unexpected_precision_or_device", stage="diagnosis")
        return plan
    return strict_cpu_plan(cfg)


def run_prompt(session, args, prompt, flow, report=True, *, allow_reuse=False):
    chunks = []

    def stream(txt):
        if report:
            print(txt, end="", flush=True)
        else:
            chunks.append(txt)

    use_reuse = bool(allow_reuse and session.config.reuse)
    req_flow = None if session.config.weight_only == "off" else flow
    if getattr(args, "dynamic_output", False) and not args.raw and session.config.weight_only == "off":
        result = session.generate_dynamic(
            prompt,
            chat=True,
            reasoning_effort=args.effort or "off",
            max_tokens=max(args.max_tokens, 512),
            cache=False,
            reuse=use_reuse,
            reset=not use_reuse,
            on_token=stream,
        )
    else:
        result = session.generate(prompt, chat=not args.raw, prefill_ring=req_flow, max_tokens=args.max_tokens,
                                  reasoning_effort=args.effort, cache=False, reset=not use_reuse, reuse=use_reuse,
                                  on_token=stream)
    if report:
        print()
    elif "".join(chunks) != result["output"]:
        raise EngineError("stream_mismatch")
    if result["generator_calls"] != 1 or (not use_reuse and result["reused_tokens"]):
        raise EngineError("unexpected_cache_reuse")
    return result


def summary(session, r, flow):
    s = session.status()
    return dict(flow=flow, bands=s.get("bands"), residual=s.get("residual"), dense_views=s.get("dense_views"),
                fresh_decode_tps=(r["generated_tokens"] - 1) * 1000 / r["decode_ms"]
                if r["generated_tokens"] > 1 and r["decode_ms"] > 0 else None, input=r["input_tokens"], generated=r["generated_tokens"],
                first_token_ms=r["ttft_ms"], elapsed_ms=r["elapsed_ms"],
                working_mib=round(r["working_bytes"] / 2**20, 2),
                peak_worker_mib=round(r["peak_working_bytes"] / 2**20, 2),
                input_flow=r.get("input_flow"), queue=session.stream_stats)


def verify(s, args):
    pid, expected, rows = s.pid, None, []
    for depth in (0, 1, 2, "auto"):
        r = run_prompt(s, args, args.prompt, depth, report=False)
        actual = r["token_ids"], r["output"], r["input_tokens"]
        if not actual[0] or (expected is not None and actual != expected) or s.pid != pid:
            raise EngineError("empty_output_or_different_tokens_text_length_or_worker")
        expected = actual
        status = s.status()
        if status.get("weight_usage") and status["weight_usage"]["completed_graph_discrepancies"]:
            raise EngineError("unexpected_graph")
        expected_kv = {"f32"} if s.config.weight_only != "off" else {s.config.k_cache}
        observed = status.get("observed_cache")
        if s.config.weight_only != "off" and observed is None:
            raise EngineError("unexpected_kv_type")
        if observed is not None and any(set(observed[k]) != expected_kv for k in ("k", "v")):
            raise EngineError("unexpected_kv_type")
        rows.append(summary(s, r, depth))
    emit(dict(equal_ids_and_text=True, one_worker=True, cached=False, runs=rows))


def serve(s, args, flow):
    print(f"Nexus Anchor • {s.config.residual} • independent prompts, model stays loaded. :flow auto|0..4, :reset, :status, :quit")
    while True:
        try:
            q = input("> ").strip()
        except EOFError:
            return
        if not q:
            continue
        if q == ":quit":
            return
        if q == ":reset":
            s.reset()
            print("Reset.")
        elif q == ":status":
            status = s.status()
            emit(dict(flow=flow, pid=s.pid, queue=s.stream_stats, expert_views=status.get("expert_views"),
                      dense_views=status.get("dense_views"), residual=status.get("residual"),
                      cache=status.get("observed_cache"), working_bytes=status["working_bytes"]))
        elif q.startswith(":flow"):
            if len(q.split()) != 2 or q.split()[1] not in MODES:
                print(":flow auto|0|1|2|3|4")
            else:
                flow = mode(q.split()[1])
                print("Flow:", flow)
        elif q.startswith(":"):
            print(":flow auto|0..4, :reset, :status, :quit")
        else:
            try:
                reply = run_prompt(s, args, q, flow, allow_reuse=True)
                if args.stats:
                    emit(summary(s, reply, flow), info=True)
            except EngineError as e:
                if not s.pid:
                    raise
                print(f"Stopped: {e}. Request not replayed.", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("build", "doctor", "ask", "chat", "verify"):
        p = sub.add_parser(name)
        p.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD)
        if name == "build":
            p.add_argument("--jobs", type=int, default=4)
            p.add_argument("--isa", choices=SUPPORTED_BUILD_ISAS, default="auto",
                           help="Target CPU instruction set (auto detects host CPU capabilities)")
            p.add_argument("--titan-cpu", action="store_true",
                           help="Also build nexus-engine-titan (Linux x86_64 GCC or Windows x64 MSVC; explicit sse42, avx, avx2 or avx512)")
            p.add_argument("--gpu", choices=("off", "vulkan", "cuda"), default="off",
                           help="Optional GPU backend to build into nexus-engine / nexus-engine-titan (off, vulkan, cuda)")
            p.add_argument("--skip-tests", action="store_true",
                           help="Skip running ctest after build (useful for cross-ISA builds like avx512)")
            continue
        p.add_argument("--model", type=Path, required=True)
        p.add_argument("--worker", type=Path)
        p.add_argument("--profile", choices=PROFILES, default="balanced")
        p.add_argument("--residual", choices=("baseline", "lean", "repair"), default="baseline",
                       help="Optional CPU split-SwiGLU approximation; repair restores boundary neurons")
        p.add_argument("--decode-policy", choices=("legacy", "bands"), default="legacy",
                       help="Opt-in exact dense GEMV bands (AVX-512: direct Q5_1/Q8_0 widening)")
        p.add_argument("--dense-policy", choices=("legacy", "anchor"), default="legacy",
                       help="Optional CPU soft retention of one dominant view; requires --dense-window-mib")
        p.add_argument("--flow", choices=MODES, default="auto")
        for field in ("context", "batch", "ubatch", "events"):
            p.add_argument("--" + field, type=int)
        p.add_argument("--threads", type=int, default=None,
                       help="Decode threads (default: physical CPU cores)")
        p.add_argument("--threads-batch", type=int, default=None,
                       help="Prefill batch threads (default: logical CPUs, or --threads when explicitly set)")
        p.add_argument("--fast", action="store_true",
                       help="High-speed CPU preset: integer Q4_K*Q8_K without repack bloat, bands, lossless n-gram verify=4/4")
        p.add_argument("--weight-only", choices=("fused", "off", "reference"), default=None,
                       help="Weight-only F32 path (fused/reference) or fast quantized integer dot path (off)")
        p.add_argument("--repack", action=argparse.BooleanOptionalAction, default=None,
                       help="Enable or disable CPU weight repacking (faster prefill, higher RAM)")
        p.add_argument("--verify-window", type=int, default=None,
                       help="Lossless n-gram target verification window (0..31)")
        p.add_argument("--draft-min", type=int, default=None,
                       help="Minimum n-gram prefix match for lossless verification (2..16)")
        p.add_argument("--reuse", action="store_true",
                       help="Reuse matching KV prefix across prompts in a session")
        p.add_argument("--gpu-mib", type=int, default=0,
                       help="GPU VRAM weight budget in MiB (0 disables GPU offload; e.g. 14000 for 16 GB GPU)")
        p.add_argument("--gpu-auto", action="store_true",
                       help="Automatically detect GPU via --list-devices and set safe VRAM budget")
        p.add_argument("--device", default=None,
                       help="Explicit GPU device name (e.g. Vulkan0, CUDA0; requires --gpu-mib or --gpu-auto)")
        p.add_argument("--vk-tile-head", action="store_true",
                       help="Enable tiled Vulkan output head projection (requires --gpu-mib)")
        p.add_argument("--qwen4-preset", choices=("exact", "balanced", "turbo", "performance"), default=None,
                       help="Ready Qwen4-35B-A3B preset without weight re-quantization (<=3 GiB VRAM default)")
        p.add_argument("--split-experts", action="store_true",
                       help="Keep dense Qwen4Exp trunk on GPU while streaming cold MoE experts from host")
        p.add_argument("--experts-active", type=int, default=0,
                       help="Cap active routed experts on all layers (0 = model default)")
        p.add_argument("--experts-active-mid", type=int, default=0,
                       help="Cap active routed experts on middle layers 4..N-5 while keeping outer layers exact (e.g. 4 or 3)")
        p.add_argument("--ram-cap-mib", type=int, default=0,
                       help="Trim working set after turns when RSS exceeds this MiB cap (0 disables)")
        p.add_argument("--timeout", type=int, default=600, help="Request deadline in seconds")
        for field in ("working-mib", "reserve-mib", "expert-window-mib", "dense-window-mib"):
            p.add_argument("--" + field, type=int, default=0, help="0 disables this guard")
        if name != "doctor":
            p.add_argument("--max-tokens", type=int, default=8 if name == "verify" else 64)
            p.add_argument("--dynamic-output", action="store_true",
                           help="Adapt output token budget to prompt complexity and auto-continue truncated replies")
            template = p.add_mutually_exclusive_group()
            template.add_argument("--raw", action="store_true", help="No chat template")
            template.add_argument("--effort", choices=("off", "low", "high", "xhigh"),
                                  help="Qwen4 chat only. Does not change numeric precision.")
            if name != "verify":
                p.add_argument("--stats", action="store_true", help="Write timings and queue data to stderr")
        if name == "ask":
            p.add_argument("--prompt", required=True)
        if name == "verify":
            p.add_argument("--prompt", default="A river meets the ocean. " * 24 + "Describe the scene.")
    args = parser.parse_args()
    if args.cmd == "build":
        build(args)
        return
    cfg = make_config(args)
    plan = inspect(cfg)
    if plan.get("decode_policy", "legacy") != cfg.decode_policy:
        raise EngineError("wrong_decode_policy")
    if plan.get("dense_policy", "legacy") != cfg.dense_policy:
        raise EngineError("wrong_dense_policy")
    if args.cmd == "doctor":
        gpu_active = cfg.gpu_mib > 0 and plan.get("backend") in ("Vulkan", "CUDA")
        emit(dict(selection=plan,
                  precision="original weights / F32 dot inputs and attention KV" if cfg.weight_only != "off" else "backend quantized dot / F16 KV",
                  gpu_admission="ADMITTED" if gpu_active else "BLOCKED",
                  gpu_metrics="ACTIVE" if gpu_active else "NOT_MEASURED",
                  reason=None if gpu_active else "strict_gpu_kernel_unavailable",
                  peak_vram_baseline_bytes=None, peak_vram_candidate_bytes=None, vram_ratio=None, combined_pass=False,
                  flow=cfg.prefill_ring, events=cfg.stream_queue,
                  note="Metadata check, not an inference test, checksum or RAM guarantee."))
        return
    if plan["metadata"].get("payload_complete") is not True:
        raise EngineError("incomplete_gguf_payload")
    if cfg.expert_window_mib and not plan["metadata"].get("expert_count"):
        raise EngineError("expert_window_requires_a_routed_model")
    with NexusSession(cfg) as session:
        h = session.start()
        if h.get("decode_policy", "legacy") != cfg.decode_policy:
            raise EngineError("wrong_decode_policy")
        if h.get("dense_policy", "legacy") != cfg.dense_policy:
            raise EngineError("wrong_dense_policy")
        if h.get("residual_mode", "baseline") != cfg.residual:
            raise EngineError("wrong_residual_mode")
        if cfg.weight_only != "off":
            check_strict_ready(h, cfg, plan)
        elif h.get("backend") not in ("CPU", "Vulkan", "CUDA"):
            raise EngineError("wrong_worker_or_precision", stage="startup")
        if args.cmd == "verify":
            verify(session, args)
        elif args.cmd == "chat":
            serve(session, args, cfg.prefill_ring)
        else:
            r = run_prompt(session, args, args.prompt, cfg.prefill_ring, allow_reuse=cfg.reuse)
            if args.stats:
                emit(summary(session, r, cfg.prefill_ring), info=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, EngineError, subprocess.CalledProcessError) as exc:
        print("Nexus Anchor:", exc, file=sys.stderr)
        sys.exit(2)
    except KeyboardInterrupt:
        sys.exit(130)
