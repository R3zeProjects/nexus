"""Unified Nexus AI CLI (`nexus`): doctor, chat, draw, edit, studio, code, engine.

Zero third-party imports at module load time so `pip install` minimal wheels and
offline environments keep fast startup (<50 ms) and clean import boundaries.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .cpu_isa import DEFAULT_RELEASE_REPO, detect_cpu_capabilities, download_engine_for_host


def _find_engine_binary() -> Path | None:
    """Locate prebuilt or compiled `nexus-engine-titan` / `nexus-engine` binary."""
    exe_names = (
        ("nexus-engine-titan.exe", "nexus-engine.exe")
        if os.name == "nt"
        else ("nexus-engine-titan", "nexus-engine")
    )
    env_bin = os.environ.get("NEXUS_ENGINE_BIN", "").strip()
    candidates: list[Path] = []
    if env_bin:
        candidates.append(Path(env_bin))
    repo_root = Path(__file__).resolve().parents[1]
    dirs = [
        Path.cwd() / "bin",
        Path.cwd() / "build-flow" / "bin",
        repo_root / "bin",
        repo_root / "build-flow" / "bin",
    ]
    if os.name == "nt":
        dirs.extend([Path(r"C:\titan-win-vulkan\bin"), Path(r"C:\titan-win-avx2\bin")])
    for d in dirs:
        for exe_name in exe_names:
            candidates.append(d / exe_name)
    for cand in candidates:
        if cand.is_file():
            return cand
    for exe_name in exe_names:
        found = shutil.which(exe_name)
        if found:
            return Path(found)
    return None


def _probe_environment() -> dict[str, Any]:
    """Collect hardware, CPU ISA capabilities, optional packages, and recommended profiles."""
    caps = detect_cpu_capabilities()
    info: dict[str, Any] = {
        "nexus_version": __version__,
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "cpu_isa": caps.to_dict(),
        "ram_gb": None,
        "cuda_available": False,
        "gpu_name": None,
        "vram_gb": None,
        "triton_available": False,
        "packages": {},
        "nexus_engine_bin": None,
        "nexus_engine_isa": None,
        "recommended_image_profile": "eco",
        "recommended_llm_mode": "compact",
    }

    try:
        psutil = importlib.import_module("psutil")
        info["ram_gb"] = round(psutil.virtual_memory().total / (1024**3), 2)
    except (ImportError, OSError, AttributeError):
        info["ram_gb"] = None

    for pkg in (
        "nexus_simple",
        "nexus_image",
        "nexus_studio",
        "numpy",
        "PIL",
        "torch",
        "diffusers",
        "triton",
    ):
        try:
            mod = importlib.import_module(pkg)
            info["packages"][pkg] = getattr(mod, "__version__", "installed")
        except (ImportError, OSError, RuntimeError):
            info["packages"][pkg] = None

    info["triton_available"] = info["packages"].get("triton") is not None

    try:
        torch = importlib.import_module("torch")
        if torch.cuda.is_available():
            info["cuda_available"] = True
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["vram_gb"] = round(props.total_memory / (1024**3), 2)
    except (ImportError, OSError, RuntimeError, AttributeError):
        info["cuda_available"] = False

    eng = _find_engine_binary()
    info["nexus_engine_bin"] = str(eng) if eng else None
    if info["gpu_name"] is None and eng is not None:
        try:
            raw = subprocess.check_output(
                [str(eng), "--list-devices"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=8,
            )
            for line in raw.splitlines():
                line = line.strip()
                if line.startswith("{"):
                    dev_evt = json.loads(line)
                    gpus = [
                        d for d in dev_evt.get("devices", [])
                        if d.get("backend") in ("Vulkan", "CUDA") and int(d.get("total") or 0) > 0
                    ]
                    if gpus:
                        best = max(gpus, key=lambda d: int(d.get("total") or 0))
                        info["gpu_name"] = f"{best.get('description') or best.get('name')} ({best.get('backend')})"
                        info["vram_gb"] = round(int(best["total"]) / (1024**3), 2)
                    break
        except (OSError, subprocess.SubprocessError, ValueError, KeyError):
            pass
    if eng is not None:
        isa_meta_path = eng.with_suffix(".isa.json")
        if isa_meta_path.is_file():
            try:
                isa_meta = json.loads(isa_meta_path.read_text(encoding="utf-8"))
                info["nexus_engine_isa"] = isa_meta.get("selected_tier")
            except (OSError, json.JSONDecodeError):
                info["nexus_engine_isa"] = None

    vram = info["vram_gb"] or 0.0
    ram = info["ram_gb"] or 16.0
    if vram >= 18.0:
        info["recommended_image_profile"] = "max_speed"
    elif vram >= 7.5:
        info["recommended_image_profile"] = "eco"
    elif vram >= 4.0:
        info["recommended_image_profile"] = "ultra"
    else:
        info["recommended_image_profile"] = "nano"

    if ram >= 24.0:
        info["recommended_llm_mode"] = "compact (expert_window_mib=3072)"
    elif ram >= 12.0:
        info["recommended_llm_mode"] = "compact (expert_window_mib=1536)"
    else:
        info["recommended_llm_mode"] = "lean (expert_window_mib=512)"

    return info


def _cmd_doctor(args: argparse.Namespace) -> int:
    info = _probe_environment()
    if args.json:
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return 0

    print(f"Nexus AI v{info['nexus_version']} — Environment Doctor")
    print("-" * 52)
    print(f"Python       : {info['python']} on {info['platform']}")
    cpu_isa = info["cpu_isa"]
    isa_flags = [k for k in ("sse42", "avx", "f16c", "fma", "avx2", "avx512f", "neon") if cpu_isa.get(k)]
    print(f"CPU ISA      : tier={cpu_isa['tier']} (flags: {', '.join(isa_flags) or 'baseline'})")
    print(f"ISA Fallback : {' -> '.join(cpu_isa['fallback_chain'])}")
    print(
        f"System RAM   : {info['ram_gb']} GiB"
        if info["ram_gb"]
        else "System RAM   : (install psutil for exact RAM)"
    )
    if info["cuda_available"]:
        print(f"CUDA GPU     : {info['gpu_name']} ({info['vram_gb']} GiB VRAM)")
    else:
        print("CUDA GPU     : not detected (CPU / external server mode)")
    triton_hint = "pip install triton-windows" if os.name == "nt" else "pip install triton"
    triton_str = "READY" if info["triton_available"] else f"not installed ({triton_hint})"
    print(f"Triton NF4   : {triton_str}")
    install_cmd = ".\\install.ps1" if os.name == "nt" else "./install.sh"
    engine_hint = f"not found (run {install_cmd} or nexus download-engine)"
    engine_str = info["nexus_engine_bin"] or engine_hint
    if info["nexus_engine_isa"]:
        engine_str = f"{engine_str} [isa={info['nexus_engine_isa']}]"
    print(f"nexus-engine : {engine_str}")
    print("Packages     : " + ", ".join(f"{k}={v or 'missing'}" for k, v in info["packages"].items()))
    print("-" * 52)
    print(f"Recommended image profile : {info['recommended_image_profile']}")
    print(f"Recommended LLM mode      : {info['recommended_llm_mode']}")
    return 0


def _cmd_download_engine(args: argparse.Namespace) -> int:
    exe_name = "nexus-engine.exe" if os.name == "nt" else "nexus-engine"
    dest = Path(args.dest) if args.dest else Path.cwd() / "bin" / exe_name
    version = args.version or f"v{__version__}"
    try:
        meta = download_engine_for_host(
            dest,
            version=version,
            isa=args.isa,
            repo=args.repo,
            verify_sha256=not args.no_verify,
            smoke_test=not args.no_smoke,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(meta, indent=2, ensure_ascii=False))
    else:
        print(
            f"Installed {meta['asset']} (tier={meta['selected_tier']}, "
            f"sha256_verified={meta['sha256_verified']}, smoke_tested={meta['smoke_tested']}) -> {meta['path']}"
        )
    return 0


def _parse_region(value: str) -> tuple[float, float, float, float]:
    try:
        left, top, right, bottom = map(float, value.split(","))
        if 0 <= left < right <= 1 and 0 <= top < bottom <= 1:
            return left, top, right, bottom
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("expected left,top,right,bottom in [0,1] with positive area")


def _cmd_image(args: argparse.Namespace) -> int:
    try:
        nexus_image = importlib.import_module("nexus_image")
    except ImportError as exc:
        print(
            f"nexus_image is not available: {exc}\nInstall extras: pip install -e '.[image]'", file=sys.stderr
        )
        return 1
    out = Path(args.out).expanduser()
    kwargs = {"profile": args.profile, "output": out}
    if args.seed is not None:
        kwargs["seed"] = args.seed
    if args.model_dir:
        kwargs["model_dir"] = args.model_dir

    out.parent.mkdir(parents=True, exist_ok=True)
    if args.command == "draw":
        if min(args.width, args.height) <= 0 or (args.steps is not None and args.steps < 1):
            raise ValueError("width, height and steps must be positive")
        result = nexus_image.draw(args.prompt, size=(args.width, args.height), steps=args.steps, **kwargs)
    else:
        if not 0 <= args.strength <= 1:
            raise ValueError("--strength must be between 0 and 1")
        result = nexus_image.edit(args.image, args.prompt, area=args.region, strength=args.strength, **kwargs)
    if not isinstance(result, dict) or not out.is_file() or not out.stat().st_size:
        raise RuntimeError(f"no image written to {out}")
    print(f"Saved {out} (profile={result.get('profile', args.profile)})")
    return 0


def _cmd_replace(args: argparse.Namespace) -> int:
    """Replace a selected detail using aligned local pixels instead of a model."""
    try:
        from nexus_image import edit_image_region
    except ModuleNotFoundError as exc:
        if exc.name not in {"numpy", "PIL"}:
            raise
        raise RuntimeError(
            f'{exc}\nInstall image dependencies: python -m pip install "numpy>=1.24" "Pillow>=10.0"'
        ) from None

    try:
        result = edit_image_region(
            args.image, replacement=args.replacement, mask=args.mask, bbox=args.region,
            output_path=args.out, overwrite=args.overwrite,
        )
    except FileExistsError as exc:
        raise ValueError(f"{exc}; use --overwrite only to replace an existing output") from None
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        print(f"Saved {result['image_path']} (changed={result['changed_pixels']}, locked={result['locked_pixels']})")
    return 0


def _cmd_edit_cpu(args: argparse.Namespace) -> int:
    """Apply a reproducible built-in NumPy expert to one local selection."""
    try:
        from nexus_image import edit_image_region
    except ModuleNotFoundError as exc:
        if exc.name not in {"numpy", "PIL"}:
            raise
        raise RuntimeError(
            f'{exc}\nInstall image dependencies: python -m pip install "numpy>=1.24" "Pillow>=10.0"'
        ) from None

    try:
        result = edit_image_region(
            args.image, mask=args.mask, bbox=args.region, region=args.expert,
            cpu_expert_seed=args.seed, output_path=args.out, overwrite=args.overwrite,
        )
    except FileExistsError as exc:
        raise ValueError(f"{exc}; use --overwrite only to replace an existing output") from None
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        print(f"Saved {result['image_path']} (CPU seed={args.seed}, changed={result['changed_pixels']})")
    return 0


def _cmd_native_chat(args: argparse.Namespace) -> int:
    from dataclasses import replace

    from .native_engine import NativeConfig, NexusSession, check_strict_ready, strict_cpu_plan

    eng = Path(args.engine).expanduser() if args.engine else _find_engine_binary()
    if eng is None or not eng.is_file():
        raise ValueError("nexus-engine not found. Use nexus download-engine or python start.py build")
    model = Path(args.model).expanduser()
    if not model.is_file():
        raise ValueError(f"GGUF file not found: {model}")
    if not 0 <= args.window_mib <= 1048576 or args.max_tokens < 1:
        raise ValueError("need --window-mib 0..1048576 and a positive --max-tokens")

    # Probe without a window: a dense GGUF would reject an expert window
    # before it could report its architecture. Do not infer this from filenames.
    cfg = NativeConfig.for_model(
        eng,
        model,
        weight_only="fused",
        map_policy="demand",
        kv_pages="demand",
        batch=16,
        ubatch=16,
        answers_mib=0,
        reuse=False,
        telemetry=False,
    )
    plan = strict_cpu_plan(cfg)
    metadata = plan.get("metadata") or {}
    if metadata.get("payload_complete") is not True:
        raise ValueError("incomplete_gguf_payload")
    if args.max_tokens >= plan.get("context", cfg.context):
        raise ValueError("--max-tokens must be below the selected context size")
    experts = metadata.get("expert_count")
    if type(experts) is not int or experts < 0:
        raise ValueError("invalid or missing GGUF expert count")
    cfg = replace(
        cfg,
        weight_only=plan["weight_only"],
        expert_window_mib=args.window_mib if experts else 0,
        dense_window_mib=0 if experts else args.window_mib,
    )
    with NexusSession(cfg) as sess:
        check_strict_ready(sess.start(), cfg, plan)
        row = sess.generate(args.prompt, chat=True, max_tokens=args.max_tokens, cache=False, reuse=False)
    if not isinstance(row.get("output"), str) or not row["output"].strip():
        raise RuntimeError("no text returned by the native worker")
    print(row["output"])
    return 0


class _ExplicitNativeWindow(argparse.Action):
    """Distinguish an explicit legacy limit from the unchanged default."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        namespace._legacy_native_window = True


def _cmd_native_joined(args: argparse.Namespace) -> int:
    from dataclasses import asdict

    from .joined_native import JoinedNative

    if args.joined_lock is None or args.joined_lock_sha256 is None or args.joined_model_sha256 is None:
        raise ValueError("--joined-lock requires --joined-lock-sha256 and --joined-model-sha256")
    if args.engine is not None or getattr(args, "_legacy_native_window", False):
        raise ValueError("--engine and --window-mib are legacy-only; use --joined-window-mib for S26")

    opts = {}
    if args.joined_window_mib is not None:
        opts["window_bytes"] = args.joined_window_mib << 20
    if args.joined_timeout_ms is not None:
        opts["timeout_ms"] = args.joined_timeout_ms
    if args.joined_projection_workers is not None:
        opts["projection_workers"] = args.joined_projection_workers
    result = JoinedNative(
        lock=Path(args.joined_lock).expanduser(),
        lock_sha256=args.joined_lock_sha256,
        model=args.model,
        model_sha256=args.joined_model_sha256,
        **opts,
    ).generate(args.prompt, system=args.joined_system, max_tokens=args.max_tokens)
    if not result.output.strip():
        raise RuntimeError("no text returned by the explicitly selected worker")
    print(json.dumps(asdict(result), ensure_ascii=False) if args.joined_json else result.output)
    return 0


def _native_join_requested(args: argparse.Namespace) -> bool:
    return args.joined_json or any(
        getattr(args, name) is not None
        for name in (
            "joined_lock", "joined_lock_sha256", "joined_model_sha256", "joined_system",
            "joined_timeout_ms", "joined_window_mib", "joined_projection_workers",
        )
    )


def _cmd_joined(args: argparse.Namespace) -> int:
    from .joined_engine import JoinedEngine

    selection = JoinedEngine(lock=Path(args.lock).expanduser(), lock_sha256=args.lock_sha256)
    with selection.open(
        model=Path(args.model).expanduser().absolute(),
        profile=args.profile,
        startup_timeout_ms=args.startup_timeout_ms,
        transport_timeout_ms=args.transport_timeout_ms,
    ) as session:
        answer = session.generate(args.prompt, max_tokens=args.max_tokens, timeout_ms=args.timeout_ms)
        result = {
            "output": answer.output,
            "token_ids": answer.token_ids,
            "finish_reason": answer.finish_reason,
            "profile": session.ready.profile,
            "protocol": session.ready.protocol,
            "titan_commit": selection.titan_commit,
            "engine_commit": selection.engine_commit,
            "worker": str(selection.worker),
            "worker_sha256": session.worker_sha256,
        }
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        print(answer.output)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nexus",
        description=f"Nexus AI v{__version__} — unified CLI for local LLM, memory, image, and studio workflows",
    )
    parser.add_argument("--version", action="version", version=f"nexus {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser(
        "doctor", help="Inspect hardware, CPU ISA, CUDA/Triton, nexus-engine binary, and profiles"
    )
    p_doc.add_argument("--json", action="store_true", help="Print diagnostics as JSON")

    p_dl = sub.add_parser(
        "download-engine", help="Auto-detect CPU ISA and download matching prebuilt nexus-engine binary"
    )
    p_dl.add_argument(
        "--version", default=f"v{__version__}", help="GitHub release tag (default: current version)"
    )
    p_dl.add_argument(
        "--isa", default="auto", choices=("auto", "avx512", "avx2", "avx", "sse42"), help="CPU ISA tier"
    )
    p_dl.add_argument(
        "--dest", default=None, help="Destination executable path (default: ./bin/nexus-engine.exe)"
    )
    p_dl.add_argument("--repo", default=DEFAULT_RELEASE_REPO, help="GitHub repo slug")
    p_dl.add_argument(
        "--no-verify",
        action="store_true",
        help="Download only with explicit --no-smoke; never probe unverified binaries",
    )
    p_dl.add_argument("--no-smoke", action="store_true", help="Skip --list-devices hardware smoke test")
    p_dl.add_argument("--json", action="store_true", help="Print installation metadata as JSON")

    p_draw = sub.add_parser(
        "draw", help="Generate an image locally via nexus_image (Z-Image-Turbo / eco Triton NF4->FP8)"
    )
    p_draw.add_argument("prompt", help="Text prompt to render")
    p_draw.add_argument("-o", "--out", default="nexus_output.png", help="Output PNG path")
    p_draw.add_argument(
        "--profile", default="eco", help="Resource profile (eco, ultra, nano, max_speed, auto)"
    )
    p_draw.add_argument("--width", type=int, default=768, help="Output width in pixels")
    p_draw.add_argument("--height", type=int, default=768, help="Output height in pixels")
    p_draw.add_argument("--steps", type=int, default=None, help="Override inference steps")
    p_draw.add_argument("--seed", type=int, default=None, help="Deterministic seed")
    p_draw.add_argument("--model-dir", default=None, help="Local diffusion model directory")

    p_edit = sub.add_parser("edit", help="Run C1 continuity masked edit on an existing image")
    p_edit.add_argument("image", help="Source image path")
    p_edit.add_argument("prompt", help="Edit instruction prompt")
    p_edit.add_argument("-o", "--out", default="nexus_edited.png", help="Output PNG path")
    p_edit.add_argument("--region", type=_parse_region, help="Normalized left,top,right,bottom (0..1)")
    p_edit.add_argument("--strength", type=float, default=0.65, help="Denoising edit strength (0..1)")
    p_edit.add_argument("--profile", default="eco", help="Resource profile")
    p_edit.add_argument("--seed", type=int, default=None, help="Deterministic seed")
    p_edit.add_argument("--model-dir", default=None, help="Local diffusion model directory")

    p_replace = sub.add_parser("replace", help="Replace an aligned image detail locally without a model")
    p_replace.add_argument("image", help="Original RGB image")
    p_replace.add_argument("replacement", help="Aligned replacement image of the same size")
    selection = p_replace.add_mutually_exclusive_group(required=True)
    selection.add_argument("--mask", help="Grayscale mask: black keeps, white replaces, gray blends")
    selection.add_argument("--region", type=_parse_region, help="Normalized left,top,right,bottom (0..1)")
    p_replace.add_argument("-o", "--out", default="nexus_replaced.png", help="Destination PNG")
    p_replace.add_argument("--overwrite", action="store_true", help="Replace an existing output, never inputs")
    p_replace.add_argument("--json", action="store_true", help="Print output path and pixel counts as JSON")

    p_cpu = sub.add_parser("edit-cpu", help="Repeatable selected-region edit with a built-in NumPy expert")
    p_cpu.add_argument("image", help="Original RGB image")
    p_cpu.add_argument("--seed", required=True, type=int, help="CPU expert seed (integer from 0 to 2**64-1)")
    p_cpu.add_argument("--expert", help="Built-in region expert, default plumage_fur")
    cpu_selection = p_cpu.add_mutually_exclusive_group(required=True)
    cpu_selection.add_argument("--mask", help="Grayscale mask: black keeps the original RGB")
    cpu_selection.add_argument("--region", type=_parse_region, help="Normalized left,top,right,bottom (0..1)")
    p_cpu.add_argument("-o", "--out", default="nexus_cpu_edited.png", help="Destination PNG")
    p_cpu.add_argument("--overwrite", action="store_true", help="Replace an existing output, never inputs")
    p_cpu.add_argument("--json", action="store_true", help="Print seed, backend, and pixel counts as JSON")

    p_nchat = sub.add_parser("native", help="Run local GGUF inference directly on native nexus-engine")
    p_nchat.add_argument("--model", required=True, help="Path to local .gguf model")
    p_nchat.add_argument("prompt", help="Prompt text")
    p_nchat.add_argument("--engine", default=None, help="Explicit path to nexus-engine executable")
    p_nchat.add_argument(
        "--window-mib",
        type=int,
        action=_ExplicitNativeWindow,
        default=1536,
        help="Mapped expert (MoE) or dense window, MiB. 0 disables it. Not total RAM.",
    )
    p_nchat.add_argument("--max-tokens", type=int, default=256, help="Maximum tokens to generate")

    p_nchat.add_argument("--joined-lock", help="Explicit S26 kit lock; never changes the default engine")
    p_nchat.add_argument("--joined-lock-sha256", help="Trusted SHA-256 of the S26 kit lock")
    p_nchat.add_argument("--joined-model-sha256", help="Trusted SHA-256 of the local Qwen GGUF")
    p_nchat.add_argument("--joined-system", help="Optional one-turn S26 system text")
    p_nchat.add_argument("--joined-timeout-ms", type=int, help="S26 model check and generation deadline")
    p_nchat.add_argument("--joined-window-mib", type=int, help="S26 weight window, MiB (1..64; default 1)")
    p_nchat.add_argument(
        "--joined-projection-workers", type=int, choices=(1, 2),
        help="S26 gate/up projection workers (default 1; 2 requires the 0.8.57 kit and two eligible CPUs)",
    )
    p_nchat.add_argument("--joined-json", action="store_true", help="Include S26 token IDs and verified provenance")

    p_join = sub.add_parser("joined", help="Opt in to a pinned standalone CPU worker from a Titan engine kit")
    p_join.add_argument("--lock", required=True, help="Local join-lock.json from the kit")
    p_join.add_argument("--lock-sha256", required=True, help="Trusted SHA-256 of that lock")
    p_join.add_argument("--model", required=True, help="Path to a local GGUF model")
    p_join.add_argument("prompt", help="Prompt text")
    p_join.add_argument("--profile", default="direct", choices=("direct", "staged"))
    p_join.add_argument("--max-tokens", type=int, default=32)
    p_join.add_argument("--timeout-ms", type=int, default=120000, help="Worker generation deadline")
    p_join.add_argument("--startup-timeout-ms", type=int, default=120000, help="Time to start and verify")
    p_join.add_argument("--transport-timeout-ms", type=int, default=30000, help="Extra IPC timeout")
    p_join.add_argument("--json", action="store_true", help="Include token IDs and verified worker metadata")

    sub.add_parser("chat", add_help=False, help="Memory-augmented chat via nexus-simple CLI")
    sub.add_parser("ask", add_help=False, help="Memory-augmented single-turn ask via nexus-simple CLI")
    sub.add_parser("memory", add_help=False, help="Forward all arguments to nexus-simple CLI")
    sub.add_parser("studio", add_help=False, help="Launch Nexus Studio multimodal IDE/server")
    sub.add_parser("code", add_help=False, help="Alias for `nexus studio`")
    sub.add_parser("engine", add_help=False, help="Build or run native engine via start.py")
    return parser


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] in ("chat", "ask"):
        from . import cli as simple_cli

        return int(simple_cli.main(raw))
    if raw and raw[0] == "memory":
        from . import cli as simple_cli

        return int(simple_cli.main(raw[1:]))
    if raw and raw[0] in ("studio", "code"):
        try:
            studio_main = importlib.import_module("nexus_studio.__main__")
        except ImportError as exc:
            print(f"Nexus Studio is not available: {exc}", file=sys.stderr)
            return 1
        return studio_main.main(raw[1:], prog=f"nexus {raw[0]}")
    if raw and raw[0] == "engine":
        start_py = Path(__file__).resolve().parents[1] / "start.py"
        if not start_py.is_file():
            print("start.py not found in repository root.", file=sys.stderr)
            return 1
        return subprocess.call([sys.executable, str(start_py), *raw[1:]])

    args = build_parser().parse_args(raw)
    if args.command == "doctor":
        return _cmd_doctor(args)
    if args.command == "download-engine":
        return _cmd_download_engine(args)
    try:
        if args.command in ("draw", "edit"):
            return _cmd_image(args)
        if args.command == "replace":
            return _cmd_replace(args)
        if args.command == "edit-cpu":
            return _cmd_edit_cpu(args)
        if args.command == "native":
            if _native_join_requested(args):
                return _cmd_native_joined(args)
            return _cmd_native_chat(args)
        if args.command == "joined":
            return _cmd_joined(args)
    except (OSError, RuntimeError, ValueError, ImportError) as exc:
        print(f"nexus {args.command}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
