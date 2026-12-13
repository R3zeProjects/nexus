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


def _find_engine_binary() -> Path | None:
    """Locate prebuilt or compiled `nexus-engine` binary."""
    exe_name = "nexus-engine.exe" if os.name == "nt" else "nexus-engine"
    env_bin = os.environ.get("NEXUS_ENGINE_BIN", "").strip()
    candidates: list[Path] = []
    if env_bin:
        candidates.append(Path(env_bin))
    repo_root = Path(__file__).resolve().parents[1]
    candidates.extend(
        [
            Path.cwd() / "bin" / exe_name,
            Path.cwd() / "build-flow" / "bin" / exe_name,
            repo_root / "bin" / exe_name,
            repo_root / "build-flow" / "bin" / exe_name,
        ]
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    found = shutil.which(exe_name)
    return Path(found) if found else None


def _probe_environment() -> dict[str, Any]:
    """Collect hardware, optional packages, and recommended Nexus profiles."""
    info: dict[str, Any] = {
        "nexus_version": __version__,
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "ram_gb": None,
        "cuda_available": False,
        "gpu_name": None,
        "vram_gb": None,
        "triton_available": False,
        "packages": {},
        "nexus_engine_bin": None,
        "recommended_image_profile": "eco",
        "recommended_llm_mode": "compact",
    }

    try:
        psutil = importlib.import_module("psutil")
        info["ram_gb"] = round(psutil.virtual_memory().total / (1024**3), 2)
    except (ImportError, OSError, AttributeError):
        info["ram_gb"] = None

    for pkg in ("nexus_simple", "nexus_image", "nexus_studio", "numpy", "PIL", "torch", "diffusers", "triton"):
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
    print(f"System RAM   : {info['ram_gb']} GiB" if info["ram_gb"] else "System RAM   : (install psutil for exact RAM)")
    if info["cuda_available"]:
        print(f"CUDA GPU     : {info['gpu_name']} ({info['vram_gb']} GiB VRAM)")
    else:
        print("CUDA GPU     : not detected (CPU / external server mode)")
    print(f"Triton NF4   : {'READY' if info['triton_available'] else 'not installed (pip install triton-windows on Windows)'}")
    engine_hint = "not found (run .\\install.ps1 or python start.py build)"
    engine_str = info["nexus_engine_bin"] or engine_hint
    print(f"nexus-engine : {engine_str}")
    print("Packages     : " + ", ".join(f"{k}={v or 'missing'}" for k, v in info["packages"].items()))
    print("-" * 52)
    print(f"Recommended image profile : {info['recommended_image_profile']}")
    print(f"Recommended LLM mode      : {info['recommended_llm_mode']}")
    return 0


def _cmd_draw(args: argparse.Namespace) -> int:
    try:
        nexus_image = importlib.import_module("nexus_image")
    except ImportError as exc:
        print(f"nexus_image is not available: {exc}\nInstall extras: pip install -e '.[image]'", file=sys.stderr)
        return 1

    kwargs: dict[str, Any] = {
        "width": args.width,
        "height": args.height,
        "profile": args.profile,
    }
    if args.seed is not None:
        kwargs["seed"] = args.seed
    if args.model_dir:
        kwargs["model_dir"] = args.model_dir
    if args.steps is not None:
        kwargs["steps"] = args.steps

    res = nexus_image.draw(args.prompt, **kwargs)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    res.image.save(out)
    print(f"Saved {out} ({res.image.width}x{res.image.height}, profile={args.profile})")
    return 0


def _cmd_edit(args: argparse.Namespace) -> int:
    try:
        nexus_image = importlib.import_module("nexus_image")
    except ImportError as exc:
        print(f"nexus_image is not available: {exc}\nInstall extras: pip install -e '.[image]'", file=sys.stderr)
        return 1

    kwargs: dict[str, Any] = {
        "profile": args.profile,
        "strength": args.strength,
    }
    if args.seed is not None:
        kwargs["seed"] = args.seed
    if args.model_dir:
        kwargs["model_dir"] = args.model_dir
    if args.region:
        kwargs["region"] = args.region

    res = nexus_image.edit(args.image, args.prompt, **kwargs)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    res.image.save(out)
    print(f"Saved edited image to {out} ({res.image.width}x{res.image.height})")
    return 0


def _cmd_native_chat(args: argparse.Namespace) -> int:
    from .native_engine import NativeConfig, NexusSession

    eng = Path(args.engine) if args.engine else _find_engine_binary()
    if eng is None or not eng.is_file():
        print(
            "nexus-engine binary not found. Run .\\install.ps1 to download v0.7.1 prebuilt binary "
            "or `python start.py build` to compile from source.",
            file=sys.stderr,
        )
        return 1

    cfg = NativeConfig.for_model(
        str(eng),
        args.model,
        expert_window_mib=args.window_mib,
        batch=16,
        ubatch=16,
    )
    with NexusSession(cfg) as sess:
        row = sess.generate(args.prompt, chat=True, max_tokens=args.max_tokens)
        print(row.get("text", ""))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nexus",
        description=f"Nexus AI v{__version__} — unified CLI for local LLM, memory, image, and studio workflows",
    )
    parser.add_argument("--version", action="version", version=f"nexus {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Inspect hardware, CUDA/Triton, nexus-engine binary, and recommended profiles")
    p_doc.add_argument("--json", action="store_true", help="Print diagnostics as JSON")

    p_draw = sub.add_parser("draw", help="Generate an image locally via nexus_image (Z-Image-Turbo / eco Triton NF4->FP8)")
    p_draw.add_argument("prompt", help="Text prompt to render")
    p_draw.add_argument("-o", "--out", default="nexus_output.png", help="Output PNG path")
    p_draw.add_argument("--profile", default="eco", help="Resource profile (eco, ultra, nano, max_speed, auto)")
    p_draw.add_argument("--width", type=int, default=768, help="Output width in pixels")
    p_draw.add_argument("--height", type=int, default=768, help="Output height in pixels")
    p_draw.add_argument("--steps", type=int, default=None, help="Override inference steps")
    p_draw.add_argument("--seed", type=int, default=None, help="Deterministic seed")
    p_draw.add_argument("--model-dir", default=None, help="Local diffusion model directory")

    p_edit = sub.add_parser("edit", help="Run C1 continuity masked edit on an existing image")
    p_edit.add_argument("image", help="Source image path")
    p_edit.add_argument("prompt", help="Edit instruction prompt")
    p_edit.add_argument("-o", "--out", default="nexus_edited.png", help="Output PNG path")
    p_edit.add_argument("--region", default=None, help="Optional region box or target hint")
    p_edit.add_argument("--strength", type=float, default=0.65, help="Denoising edit strength (0..1)")
    p_edit.add_argument("--profile", default="eco", help="Resource profile")
    p_edit.add_argument("--seed", type=int, default=None, help="Deterministic seed")
    p_edit.add_argument("--model-dir", default=None, help="Local diffusion model directory")

    p_nchat = sub.add_parser("native", help="Run local GGUF inference directly on native nexus-engine")
    p_nchat.add_argument("--model", required=True, help="Path to local .gguf model")
    p_nchat.add_argument("prompt", help="Prompt text")
    p_nchat.add_argument("--engine", default=None, help="Explicit path to nexus-engine executable")
    p_nchat.add_argument("--window-mib", type=int, default=1536, help="Expert/dense window size in MiB")
    p_nchat.add_argument("--max-tokens", type=int, default=256, help="Maximum tokens to generate")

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
            print(f"nexus_studio is not available: {exc}\nInstall extras: pip install -e '.[studio]'", file=sys.stderr)
            return 1
        sys.argv = ["nexus-studio", *raw[1:]]
        res = studio_main.main()
        return int(res) if isinstance(res, int) else 0
    if raw and raw[0] == "engine":
        start_py = Path(__file__).resolve().parents[1] / "start.py"
        if not start_py.is_file():
            print("start.py not found in repository root.", file=sys.stderr)
            return 1
        return subprocess.call([sys.executable, str(start_py), *raw[1:]])

    args = build_parser().parse_args(raw)
    if args.command == "doctor":
        return _cmd_doctor(args)
    if args.command == "draw":
        return _cmd_draw(args)
    if args.command == "edit":
        return _cmd_edit(args)
    if args.command == "native":
        return _cmd_native_chat(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
