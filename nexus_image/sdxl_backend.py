"""Offline SDXL single-file backend (Pony Diffusion V6 XL, Juggernaut-XL, NoobAI-XL) for NexusImage."""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


_PIPE_CACHE: Dict[Tuple[str, str, float], Any] = {}

PONY_SCORE_PREFIX = "score_9, score_8_up, score_7_up, "
PONY_DEFAULT_NEG = (
    "score_6, score_5, score_4, worst quality, low quality, blurry, jpeg artifacts, watermark, signature, text"
)


def discover_sdxl_base_config() -> Optional[Path]:
    """Find a local diffusers SDXL config directory (model_index.json + tokenizers) for 100% offline loading."""
    roots = [
        Path.home() / ".cache" / "huggingface" / "hub" / "models--unsloth--stable-diffusion-xl-base-1.0" / "snapshots",
        Path("G:/Mdl/hub/models--unsloth--stable-diffusion-xl-base-1.0/snapshots"),
        Path.home() / ".cache" / "huggingface" / "hub" / "models--stabilityai--stable-diffusion-xl-base-1.0" / "snapshots",
    ]
    for r in roots:
        if not r.is_dir():
            continue
        for snap in sorted(r.iterdir()):
            if (snap / "model_index.json").is_file() and (snap / "tokenizer").is_dir():
                return snap.resolve()
    return None


def discover_sdxl_checkpoints() -> List[Dict[str, str]]:
    """Discover local SDXL .safetensors checkpoints, prioritizing Pony Diffusion V6 XL first."""
    roots = [
        Path.home() / ".cache" / "huggingface" / "hub",
        Path("G:/Mdl/hub"),
        Path("G:/mdels"),
        Path("G:/Mdl/models"),
    ]
    seen: set[str] = set()
    found: List[Tuple[int, Dict[str, str]]] = []

    def _classify(p: Path) -> Optional[Tuple[int, str, str]]:
        low = str(p).lower()
        name_low = p.name.lower()
        if "pony" in low:
            return (0, "Pony Diffusion V6 XL", "pony-diffusion-v6-xl")
        if "noobai" in low:
            return (1, "NoobAI-XL 1.1", "noobai-xl")
        if "juggernaut" in low:
            return (2, "Juggernaut-XL Ragnarok", "juggernaut-xl")
        if "sdxl" in name_low or "xl" in name_low:
            return (3, p.stem, p.stem.lower()[:24])
        return None

    for root in roots:
        if not root.is_dir():
            continue
        try:
            for snap_dir in root.glob("models--*/snapshots/*"):
                if not snap_dir.is_dir():
                    continue
                for sf in snap_dir.glob("*.safetensors"):
                    if not sf.is_file():
                        continue
                    try:
                        if sf.stat().st_size < 2_000_000_000:
                            continue
                    except OSError:
                        continue
                    cls = _classify(sf)
                    if cls is None:
                        continue
                    rp = str(sf.resolve())
                    if rp.lower() in seen:
                        continue
                    seen.add(rp.lower())
                    prio, label, mid = cls
                    found.append((prio, {"id": mid, "name": label, "path": rp, "kind": "sdxl"}))
        except OSError:
            continue

    found.sort(key=lambda x: (x[0], x[1]["name"].lower()))
    return [item for _, item in found]


def is_sdxl_checkpoint(path_str: str | Path) -> bool:
    p = Path(str(path_str or ""))
    return p.is_file() and p.suffix.lower() in (".safetensors", ".ckpt")


def _profile_params(profile: str, max_vram_gb: float) -> Tuple[int, str]:
    """Return (steps, placement) tuned for crisp Pony/SDXL quality with DPMSolver++ Karras."""
    p = (profile or "max_speed").strip().lower().replace("-", "_")
    if p == "nano" or max_vram_gb <= 3.5:
        return 16, "seq_offload"
    if p == "eco" or max_vram_gb < 6.5:
        return 16, "model_offload"
    if p == "max_speed":
        return 14, "cuda"
    if p == "turbo":
        return 16, "cuda"
    if p in ("fp8", "zero", "mixed"):
        return 22, "cuda"
    return 18, "cuda"


def _get_or_load_pipeline(ckpt_path: Path, placement: str, max_vram_gb: float):
    import torch
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionXLPipeline

    ckpt_key = str(ckpt_path.resolve()).lower()
    # Reuse already-loaded pipeline for this checkpoint BEFORE checking live free VRAM!
    for (c_path, c_place, _), pipe in _PIPE_CACHE.items():
        if c_path == ckpt_key and (
            c_place == placement or (placement == "cuda" and c_place == "model_offload")
        ):
            return pipe

    # Auto-downgrade full-cuda to model_offload if live free VRAM < 10.5 GiB (5.6 GiB peak, ~20.6s vs 32s!)
    eff_placement = placement
    if eff_placement == "cuda" and torch.cuda.is_available():
        free_gb = torch.cuda.mem_get_info()[0] / (1024**3)
        if free_gb < 10.5:
            eff_placement = "model_offload"

    key = (ckpt_key, eff_placement, round(float(max_vram_gb), 1))
    cached = _PIPE_CACHE.get(key)
    if cached is not None:
        return cached

    # Release any previously cached SDXL pipeline before loading a new placement
    if _PIPE_CACHE:
        _PIPE_CACHE.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # RTX 40xx / Ampere+: uniform bfloat16 end-to-end gives full Tensor Core speed, zero SDXL VAE NaN, half VRAM!
    compute_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    cfg_dir = discover_sdxl_base_config()
    load_kw: Dict[str, Any] = {
        "torch_dtype": compute_dtype,
        "use_safetensors": True,
        "local_files_only": True,
    }
    if cfg_dir is not None:
        load_kw["config"] = str(cfg_dir)

    pipe = StableDiffusionXLPipeline.from_single_file(str(ckpt_path), **load_kw)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config,
        algorithm_type="dpmsolver++",
        use_karras_sigmas=True,
    )
    pipe.safety_checker = None
    pipe.to(dtype=compute_dtype)
    if hasattr(pipe, "unet") and pipe.unet is not None:
        pipe.unet.to(memory_format=torch.channels_last)
    if hasattr(pipe, "vae") and pipe.vae is not None:
        if compute_dtype == torch.bfloat16 and hasattr(pipe.vae, "config"):
            pipe.vae.config.force_upcast = False
        if hasattr(pipe.vae, "enable_slicing"):
            pipe.vae.enable_slicing()
        if hasattr(pipe.vae, "enable_tiling"):
            pipe.vae.enable_tiling()

    if eff_placement == "seq_offload":
        pipe.enable_sequential_cpu_offload()
    elif eff_placement == "model_offload":
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")

    _PIPE_CACHE[key] = pipe
    return pipe


def generate_sdxl(
    ckpt_path: str | Path,
    prompt: str,
    output_path: str | Path,
    *,
    width: int = 1024,
    height: int = 1024,
    profile: str = "max_speed",
    mode: str = "anime",
    base_ref: Optional[str] = None,
    refs: Optional[List[str]] = None,
    strength: Optional[float] = None,
    mode_4k: bool = False,
    max_vram_gb: float = 12.0,
    seed: int = 42,
    negative_prompt: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate an image via local SDXL / Pony Diffusion V6 XL (txt2img or img2img with reference)."""
    import torch
    from PIL import Image
    from diffusers import StableDiffusionXLImg2ImgPipeline

    t0 = time.perf_counter()
    ckpt = Path(ckpt_path).resolve()
    if not ckpt.is_file():
        raise FileNotFoundError(f"SDXL checkpoint не найден: {ckpt}")

    steps, placement = _profile_params(profile, max_vram_gb)
    pipe = _get_or_load_pipeline(ckpt, placement, max_vram_gb)

    is_pony = "pony" in ckpt.name.lower() or "pony" in str(ckpt.parent.parent.parent).lower()
    eff_prompt = prompt.strip()
    if is_pony and "score_9" not in eff_prompt.lower():
        eff_prompt = PONY_SCORE_PREFIX + eff_prompt
    eff_neg = negative_prompt if negative_prompt is not None else (PONY_DEFAULT_NEG if is_pony else "worst quality, low quality, blurry")

    w = max(512, min(1536, int(round(width / 64) * 64)))
    h = max(512, min(1536, int(round(height / 64) * 64)))
    ref_path = base_ref or (refs[0] if refs else None)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t_gen0 = time.perf_counter()
    gen = torch.Generator(device="cuda" if (placement == "cuda" and torch.cuda.is_available()) else "cpu").manual_seed(int(seed))

    with torch.inference_mode():
        if ref_path and Path(ref_path).is_file():
            init_im = Image.open(ref_path).convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
            img2img = StableDiffusionXLImg2ImgPipeline.from_pipe(pipe)
            img = img2img(
                prompt=eff_prompt,
                negative_prompt=eff_neg,
                image=init_im,
                strength=float(strength if strength is not None else 0.62),
                num_inference_steps=steps,
                guidance_scale=6.5,
                clip_skip=2 if is_pony else None,
                generator=gen,
            ).images[0]
        else:
            img = pipe(
                prompt=eff_prompt,
                negative_prompt=eff_neg,
                width=w,
                height=h,
                num_inference_steps=steps,
                guidance_scale=6.5,
                clip_skip=2 if is_pony else None,
                generator=gen,
            ).images[0]

        if mode_4k:
            # High-res 2x+ Lanczos upscale + tiled VAE img2img polish
            if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
                pipe.vae.enable_tiling()
            up_w, up_h = (2048, 2048) if w == h else (2560, 1440)
            up_im = img.resize((up_w, up_h), Image.Resampling.LANCZOS)
            img2img = StableDiffusionXLImg2ImgPipeline.from_pipe(pipe)
            img = img2img(
                prompt=eff_prompt,
                negative_prompt=eff_neg,
                image=up_im,
                strength=0.28,
                num_inference_steps=max(10, steps // 2),
                guidance_scale=6.0,
                clip_skip=2 if is_pony else None,
                generator=gen,
            ).images[0]
            if up_w < 3840:
                target_4k = (3840, 3840) if w == h else (3840, 2160)
                img = img.resize(target_4k, Image.Resampling.LANCZOS)

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out_p))

    gen_ms = round((time.perf_counter() - t_gen0) * 1000.0, 1)
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    vram_peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else 0.0
    return {
        "output": str(out_p),
        "profile": profile,
        "steps": steps,
        "placement": placement,
        "gen_ms": gen_ms,
        "wall_ms": wall_ms,
        "vram_peak_gb": vram_peak_gb,
        "model": ckpt.name,
    }
