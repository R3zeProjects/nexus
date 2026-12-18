"""Offline SDXL single-file backend (Pony Diffusion V6 XL, Juggernaut-XL, NoobAI-XL) for NexusImage."""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

from .reference_bank import (
    analyze_references,
    harmonize_image_with_references,
    resolve_reference_paths,
)

_PIPE_CACHE: dict[tuple[str, str, float], Any] = {}

PONY_SCORE_PREFIX = "score_9, score_8_up, score_7_up, "
PONY_DEFAULT_NEG = (
    "score_6, score_5, score_4, worst quality, low quality, blurry, jpeg artifacts, watermark, signature, text"
)


def discover_sdxl_base_config() -> Path | None:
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


def discover_sdxl_checkpoints() -> list[dict[str, str]]:
    """Discover local SDXL .safetensors checkpoints, prioritizing Pony Diffusion V6 XL first."""
    roots = [
        Path.home() / ".cache" / "huggingface" / "hub",
        Path("G:/Mdl/hub"),
        Path("G:/mdels"),
        Path("G:/Mdl/models"),
    ]
    seen: set[str] = set()
    found: list[tuple[int, dict[str, str]]] = []

    def _classify(p: Path) -> tuple[int, str, str] | None:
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


def _profile_params(profile: str, max_vram_gb: float) -> tuple[int, str]:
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
    load_kw: dict[str, Any] = {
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


def collect_sdxl_references(
    base_ref: str | Path | None,
    refs: list[str | Path] | str | Path | None,
    max_refs: int = 8,
) -> tuple[Path | None, list[Path]]:
    """Collect and deduplicate base_ref + refs (files or folders) for SDXL multi-reference generation."""
    limit = max(1, int(max_refs))
    seen: set[str] = set()
    resolved_base: Path | None = None
    all_refs: list[Path] = []

    def _add(p: Path) -> None:
        key = str(p.resolve()).lower()
        if key not in seen and len(all_refs) < limit:
            seen.add(key)
            all_refs.append(p.resolve())

    if base_ref is not None and str(base_ref).strip():
        bp = Path(str(base_ref).strip())
        if bp.is_file():
            resolved_base = bp.resolve()
            _add(resolved_base)

    if refs is not None:
        raw_items = refs if isinstance(refs, (list, tuple)) else [refs]
        for item in raw_items:
            if not item or not str(item).strip():
                continue
            try:
                expanded = resolve_reference_paths(item)
            except FileNotFoundError:
                continue
            for p in expanded:
                if isinstance(p, Path) and p.is_file():
                    _add(p)
                elif isinstance(p, str) and Path(p).is_file():
                    _add(Path(p))

    return resolved_base, all_refs


def _raised_cosine_ramp(length: int) -> Any:
    import numpy as np

    if length <= 1:
        return np.ones((max(1, length),), dtype=np.float32)
    return 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, length, dtype=np.float32)))


def compose_multi_reference_init(
    base_ref: Path | None,
    all_refs: list[Path],
    width: int,
    height: int,
    ref_stats: dict[str, Any] | None = None,
) -> tuple[Any, str, float]:
    """Build a unified img2img canvas from 1..N reference images with seamless raised-cosine blending."""
    import numpy as np
    from PIL import Image, ImageFilter, ImageOps

    if not all_refs:
        raise ValueError("compose_multi_reference_init requires at least one reference")

    if len(all_refs) == 1:
        with Image.open(all_refs[0]) as opened:
            fitted = ImageOps.fit(opened.convert("RGB"), (width, height), method=Image.Resampling.LANCZOS)
        return fitted, "single_img2img", 0.62

    if base_ref is not None:
        with Image.open(base_ref) as opened:
            base_im = ImageOps.fit(opened.convert("RGB"), (width, height), method=Image.Resampling.LANCZOS)
        extra_refs = all_refs[1:]
        extra_stats = analyze_references(extra_refs)
        harmonized = harmonize_image_with_references(base_im, extra_stats, blend=0.38)

        # Blend a subtle low-frequency atmospheric wash from all extra refs so every ref shapes lighting/mood.
        acc_atm = np.zeros((height, width, 3), dtype=np.float32)
        for rp in extra_refs:
            with Image.open(rp) as opened:
                im = ImageOps.fit(opened.convert("RGB"), (width, height), method=Image.Resampling.LANCZOS)
            acc_atm += np.asarray(im, dtype=np.float32) / 255.0
        atm_im = Image.fromarray(
            np.clip((acc_atm / float(len(extra_refs))) * 255.0, 0, 255).astype(np.uint8),
            mode="RGB",
        ).filter(ImageFilter.GaussianBlur(radius=max(12, min(width, height) // 24)))
        base_arr = np.asarray(harmonized, dtype=np.float32) / 255.0
        atm_arr = np.asarray(atm_im, dtype=np.float32) / 255.0
        blended = np.clip(base_arr * 0.88 + atm_arr * 0.12, 0.0, 1.0)
        out_im = Image.fromarray((blended * 255.0 + 0.5).clip(0, 255).astype(np.uint8), mode="RGB")
        return out_im, "base_plus_style_refs", 0.64

    n = len(all_refs)
    if n == 2:
        row_counts = [2] if width >= height else [1, 1]
    else:
        row_counts = [n // 2, n - (n // 2)]

    n_rows = len(row_counts)
    acc = np.zeros((height, width, 3), dtype=np.float32)
    wacc = np.zeros((height, width, 1), dtype=np.float32)
    ref_idx = 0

    for r_idx, ncols in enumerate(row_counts):
        y0 = (height * r_idx) // n_rows
        y1 = (height * (r_idx + 1)) // n_rows
        ov_y = int((y1 - y0) * 0.35)
        ey0 = max(0, y0 - ov_y) if r_idx > 0 else 0
        ey1 = min(height, y1 + ov_y) if r_idx + 1 < n_rows else height
        top_feather = (y0 - ey0 + ov_y) if r_idx > 0 else 0
        bot_feather = (ey1 - y1 + ov_y) if r_idx + 1 < n_rows else 0

        for c_idx in range(ncols):
            x0 = (width * c_idx) // ncols
            x1 = (width * (c_idx + 1)) // ncols
            ov_x = int((x1 - x0) * 0.35)
            ex0 = max(0, x0 - ov_x) if c_idx > 0 else 0
            ex1 = min(width, x1 + ov_x) if c_idx + 1 < ncols else width
            left_feather = (x0 - ex0 + ov_x) if c_idx > 0 else 0
            right_feather = (ex1 - x1 + ov_x) if c_idx + 1 < ncols else 0

            tw = max(1, ex1 - ex0)
            th = max(1, ey1 - ey0)
            with Image.open(all_refs[ref_idx]) as opened:
                tile_im = ImageOps.fit(opened.convert("RGB"), (tw, th), method=Image.Resampling.LANCZOS)
            ref_idx += 1
            tile_arr = np.asarray(tile_im, dtype=np.float32) / 255.0

            wy = np.ones(th, dtype=np.float32)
            wx = np.ones(tw, dtype=np.float32)
            fy_top = min(top_feather, th // 2)
            fy_bot = min(bot_feather, th // 2)
            fx_left = min(left_feather, tw // 2)
            fx_right = min(right_feather, tw // 2)
            if fy_top > 0:
                wy[:fy_top] = np.minimum(wy[:fy_top], _raised_cosine_ramp(fy_top))
            if fy_bot > 0:
                wy[-fy_bot:] = np.minimum(wy[-fy_bot:], _raised_cosine_ramp(fy_bot)[::-1])
            if fx_left > 0:
                wx[:fx_left] = np.minimum(wx[:fx_left], _raised_cosine_ramp(fx_left))
            if fx_right > 0:
                wx[-fx_right:] = np.minimum(wx[-fx_right:], _raised_cosine_ramp(fx_right)[::-1])

            mask = np.outer(wy, wx)[..., None]
            acc[ey0:ey1, ex0:ex1] += tile_arr * mask
            wacc[ey0:ey1, ex0:ex1] += mask

    canvas = np.clip(acc / np.maximum(wacc, 1e-5), 0.0, 1.0)
    canvas_im = Image.fromarray((canvas * 255.0 + 0.5).clip(0, 255).astype(np.uint8), mode="RGB")
    if ref_stats and ref_stats.get("count"):
        canvas_im = harmonize_image_with_references(canvas_im, ref_stats, blend=0.35)
    rec_strength = 0.74 if n == 2 else 0.78
    return canvas_im, "multi_ref_fusion", rec_strength


def generate_sdxl(
    ckpt_path: str | Path,
    prompt: str,
    output_path: str | Path,
    *,
    width: int = 1024,
    height: int = 1024,
    profile: str = "max_speed",
    mode: str = "anime",
    base_ref: str | None = None,
    refs: list[str] | None = None,
    strength: float | None = None,
    mode_4k: bool = False,
    max_vram_gb: float = 12.0,
    seed: int = 42,
    negative_prompt: str | None = None,
) -> dict[str, Any]:
    """Generate an image via local SDXL / Pony Diffusion V6 XL (txt2img or img2img with reference)."""
    import torch
    from diffusers import StableDiffusionXLImg2ImgPipeline
    from PIL import Image

    t0 = time.perf_counter()
    ckpt = Path(ckpt_path).resolve()
    if not ckpt.is_file():
        raise FileNotFoundError(f"SDXL checkpoint не найден: {ckpt}")

    steps, placement = _profile_params(profile, max_vram_gb)
    pipe = _get_or_load_pipeline(ckpt, placement, max_vram_gb)

    is_pony = "pony" in ckpt.name.lower() or "pony" in str(ckpt.parent.parent.parent).lower()
    resolved_base, all_refs = collect_sdxl_references(base_ref, refs)
    ref_stats = analyze_references(all_refs) if all_refs else {"count": 0, "prompt_suffix": ""}

    eff_prompt = prompt.strip()
    if is_pony and "score_9" not in eff_prompt.lower():
        eff_prompt = PONY_SCORE_PREFIX + eff_prompt
    if ref_stats.get("prompt_suffix") and len(eff_prompt) < 280:
        eff_prompt = f"{eff_prompt}, {ref_stats['prompt_suffix']}"
    eff_neg = negative_prompt if negative_prompt is not None else (PONY_DEFAULT_NEG if is_pony else "worst quality, low quality, blurry")

    w = max(512, min(1536, int(round(width / 64) * 64)))
    h = max(512, min(1536, int(round(height / 64) * 64)))

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t_gen0 = time.perf_counter()
    gen = torch.Generator(device="cuda" if (placement == "cuda" and torch.cuda.is_available()) else "cpu").manual_seed(int(seed))
    ref_mode = "none"

    with torch.inference_mode():
        if all_refs:
            init_im, ref_mode, rec_strength = compose_multi_reference_init(
                resolved_base,
                all_refs,
                w,
                h,
                ref_stats=ref_stats,
            )
            eff_strength = float(strength) if strength is not None else rec_strength
            img2img = StableDiffusionXLImg2ImgPipeline.from_pipe(pipe)
            img = img2img(
                prompt=eff_prompt,
                negative_prompt=eff_neg,
                image=init_im,
                strength=eff_strength,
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

        if len(all_refs) >= 2:
            img = harmonize_image_with_references(img, ref_stats, blend=0.14)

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
        "references_used": len(all_refs),
        "reference_mode": ref_mode,
    }
