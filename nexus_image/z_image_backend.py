"""NexusSimple-accelerated CUDA backend for heavy diffusion models (G:\\mdels\\Z-Image-Turbo).

Combines ``nexus_simple`` (PackedLinear INT8/INT4 quantization, 4KB-aligned MappedSlab /
PinnedBusStreamer weight streaming, and NexusMemory prompt-embedding cache) with
``ZImagePipeline``, ``ZImageImg2ImgPipeline``, and ``ZImageInpaintPipeline`` so a 6.15B
(24.6 GB F32 on disk) model runs in ~6.4 GB VRAM (~8.3 GB peak) with fast cold starts
and deadlock-free masked single-change editing.
"""
from __future__ import annotations

from contextlib import contextmanager
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Sequence

try:
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None

try:
    from PIL import Image as _PILImage
except ImportError:  # pragma: no cover
    _PILImage = None

from .continuity import estimate_pseudo_depth_and_regions, estimate_scene_lighting
from .generative_diffusion import apply_detail_micro_enhance_np
from .heavy_bridge import (
    DEFAULT_SLAB_CACHE_DIR,
    NexusPromptEmbedCache,
    load_packed_module_slab,
    quantize_module_to_device,
    recommended_quant_bits,
    resolve_resource_profile,
    save_packed_module_slab,
)
from .photoreal import apply_photoreal_camera_optics
from .reference_bank import analyze_references, harmonize_image_with_references
from .style_engine import apply_style_grading_np

DEFAULT_Z_IMAGE_DIR = Path(r"G:\mdels\Z-Image-Turbo")
_SESSION_CACHE: dict[tuple[Any, ...], "HeavyZImageSession"] = {}
POST_HOOKS: dict[str, Any] = {}


def register_post_hook(name: str, fn: Any) -> None:
    """Register a custom v0.2.0 post-processing hook ``fn(arr_rgb_float01) -> arr_rgb_float01``."""
    key = name.strip().lower()
    if not key or not callable(fn):
        raise ValueError("post hook requires a non-empty name and callable fn")
    POST_HOOKS[key] = fn


def find_cuda_python() -> Path | None:
    """Locate a Python interpreter with CUDA PyTorch + diffusers + transformers installed."""
    env_py = os.environ.get("NEXUS_IMAGE_CUDA_PYTHON", "").strip()
    candidates: list[Path] = []
    if env_py:
        candidates.append(Path(env_py))
    candidates.append(Path(sys.executable))
    candidates.extend([
        Path.home() / ".venvs" / "svyaz_cuda" / "Scripts" / "python.exe",
        Path.home() / ".venvs" / "svyaz_cuda" / "bin" / "python",
    ])
    for cand in candidates:
        if cand.is_file():
            if cand.resolve() == Path(sys.executable).resolve():
                if has_inprocess_diffusers_cuda():
                    return cand
            else:
                return cand
    return None


def has_inprocess_diffusers_cuda() -> bool:
    """Return True if current Python process has CUDA PyTorch + ZImagePipeline ready."""
    try:
        import torch
        from diffusers import ZImagePipeline  # noqa: F401
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _ensure_rgb_pil(source: str | Path | Any, target_size: tuple[int, int] | None = None):
    if _PILImage is None:
        raise RuntimeError("Pillow is required")
    if isinstance(source, _PILImage.Image):
        im = source.convert("RGB")
    elif isinstance(source, (str, Path)):
        with _PILImage.open(str(source)) as opened:
            im = opened.convert("RGB")
    else:
        arr = _np.asarray(source, dtype=_np.float32)
        if arr.ndim != 3 or arr.shape[2] < 3:
            raise ValueError(f"Expected HxWx3 image array, got {arr.shape}")
        if float(arr.max()) <= 1.5:
            arr = arr[..., :3] * 255.0
        im = _PILImage.fromarray(_np.clip(arr[..., :3] + 0.5, 0, 255).astype(_np.uint8), mode="RGB")
    if target_size is not None and im.size != target_size:
        im = im.resize(target_size, _PILImage.Resampling.LANCZOS)
    return im


def _apply_native_postprocess(
    arr_rgb: Any,
    *,
    detail_enhance: float = 0.0,
    grade: str | None = None,
    optics: bool = False,
    post_hooks: Sequence[str] | None = None,
) -> Any:
    """Apply TensorCanvas color grading / crisp camera optics, micro-detail sharpening, and custom v0.2.0 hooks."""
    out = _np.asarray(arr_rgb, dtype=_np.float32)
    if grade or optics:
        from nexus_simple.media import TensorCanvas

        h, w = out.shape[:2]
        canvas = TensorCanvas(w, h)
        canvas._arr[..., :3] = _np.clip(out, 0.0, 1.0)
        canvas._arr[..., 3] = 1.0
        if grade:
            apply_style_grading_np(canvas, str(grade))
        if optics:
            depth_norm = estimate_pseudo_depth_and_regions(canvas._arr[..., :3])[0]
            # Crisp optical finishing on neural renders: zero haze/chroma blur, gentle bloom & DoF
            apply_photoreal_camera_optics(
                canvas,
                depth_norm,
                haze_strength=0.0,
                dof_strength=0.10,
                bloom_strength=0.04,
                chroma_strength=0.0,
            )
        out = canvas._arr[..., :3].copy()
    if float(detail_enhance) > 1e-4:
        out = apply_detail_micro_enhance_np(out, strength=float(detail_enhance))
    if post_hooks:
        for hname in post_hooks:
            fn = POST_HOOKS.get(str(hname).strip().lower())
            if fn is None:
                raise KeyError(f"Unknown post hook {hname!r}; registered={sorted(POST_HOOKS)}")
            out = _np.asarray(fn(out), dtype=_np.float32)
    return _np.clip(out, 0.0, 1.0)


def _compute_quality_metrics(arr_rgb: Any) -> dict[str, Any]:
    """Compute fast deterministic image sharpness, contrast, luminance, and scene lighting metrics."""
    a = _np.asarray(arr_rgb, dtype=_np.float32)
    luma = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    gx = _np.abs(_np.diff(luma, axis=1)).mean()
    gy = _np.abs(_np.diff(luma, axis=0)).mean()
    lighting = estimate_scene_lighting(a)
    return {
        "sharpness": round(float(0.5 * (gx + gy)), 5),
        "contrast": round(float(luma.std()), 4),
        "mean_luma": round(float(luma.mean()), 4),
        "lighting": lighting,
    }


def _round_dim16(v: int) -> int:
    return max(256, int(round(v / 16.0)) * 16)


@contextmanager
def _dit_first_block_cache(
    transformer: Any,
    *,
    threshold: float = 0.0,
    total_steps: int = 9,
    stream_blocks: bool = False,
    max_vram_gb: float | None = None,
    vae_offload: bool = False,
):
    """Unified DiT First-Block TaylorSeer Cache + O(1)-VRAM Hybrid Resident/Double-Buffered Block Streamer (v0.5.7)."""
    import torch
    import torch.nn as _nn

    stats: dict[str, int] = {"steps_cached": 0, "steps_total": 0, "blocks_streamed": 0, "blocks_resident": 0}
    has_layers = transformer is not None and hasattr(transformer, "layers") and len(transformer.layers) >= 4
    do_stream = bool(stream_blocks and has_layers and torch.cuda.is_available())
    if not has_layers or (threshold <= 0.0 and not do_stream):
        try:
            yield stats
        finally:
            try:
                from nexus_simple.runtimes.packed_layers import clear_fp8_activation_cache

                clear_fp8_activation_cache()
            except Exception:
                pass
        return

    orig_layers = transformer.layers
    num_layers = len(orig_layers)
    min_skip_step = 1 if int(total_steps) <= 6 else 2
    state: dict[str, Any] = {
        "step_idx": 0,
        "consec_skips": 0,
        "skip": False,
        "prev_r0": None,
        "cached_deep": None,
        "prev_cached_deep": None,
        "prev_prev_cached_deep": None,
        "step_h0": None,
        "step_r0": None,
    }

    # Pre-capture pinned CPU tensor snapshots for O(1)-VRAM double-buffered async streaming
    pinned_snapshots: list[list[tuple[Any, bool, str, Any]]] = []
    packed_mods_per_layer: list[list[Any]] = []
    prefetch_stream = torch.cuda.Stream() if do_stream else None
    gpu_slots: dict[int, tuple[list[Any], Any]] = {}
    resident_indices: set[int] = set()

    if do_stream:
        from nexus_simple.runtimes.packed_layers import PackedLinear

        # v0.6.3: Dynamic hybrid resident packing — when vae_offload=True, VAE is on CPU during DiT so 1.75 GB
        # activation + allocator headroom suffices (fits ~25/30 blocks inside < 3.65 GB VRAM!) while clamping to live free VRAM - 2.0 GB.
        headroom_gb = 1.75 if vae_offload else 2.2
        eff_vram_cap = float(max_vram_gb) if (max_vram_gb is not None and float(max_vram_gb) >= 2.2) else 0.0
        if eff_vram_cap > 0.0:
            try:
                from nexus_simple.runtimes.bus_io import get_safe_memory_budgets

                live_bud = get_safe_memory_budgets(reserve_vram_gb=2.0, reserve_ram_gb=4.0)
                if live_bud.get("safe_vram_budget_gb", 0.0) > 0.0:
                    eff_vram_cap = min(eff_vram_cap, float(live_bud["safe_vram_budget_gb"]))
            except Exception:
                pass
        res_budget_b = int(max(0.0, eff_vram_cap - headroom_gb) * (1024 ** 3)) if eff_vram_cap > headroom_gb else 0
        res_used_b = 0

        for idx_l, layer in enumerate(orig_layers):
            snap: list[tuple[Any, bool, str, Any]] = []
            pmods: list[Any] = []
            layer_b = 0
            for m in layer.modules():
                if isinstance(m, PackedLinear):
                    pmods.append(m)
                for pname, p in list(m._parameters.items()):
                    if p is not None:
                        snap.append((m, True, pname, p))
                        layer_b += p.numel() * p.element_size()
                for bname, b in list(m._buffers.items()):
                    if b is not None:
                        snap.append((m, False, bname, b))
                        layer_b += b.numel() * b.element_size()
            pinned_snapshots.append(snap)
            packed_mods_per_layer.append(pmods)
            if res_budget_b > 0 and (res_used_b + layer_b) <= res_budget_b:
                for m, is_param, name, t in snap:
                    gt = t.to("cuda", non_blocking=True)
                    if is_param:
                        m._parameters[name] = _nn.Parameter(gt, requires_grad=False)
                    else:
                        m._buffers[name] = gt
                resident_indices.add(idx_l)
                res_used_b += layer_b
        stats["blocks_resident"] = len(resident_indices)
        first_stream_idx = next((i for i in range(num_layers) if i not in resident_indices), -1)
    else:
        first_stream_idx = -1

    def _prefetch_block(idx: int) -> None:
        if not do_stream or idx < 0 or idx >= num_layers or idx in gpu_slots or idx in resident_indices:
            return
        assert prefetch_stream is not None
        gpu_tensors: list[Any] = []
        with torch.cuda.stream(prefetch_stream):
            for _, is_param, _, t in pinned_snapshots[idx]:
                gt = t.to("cuda", non_blocking=True)
                gpu_tensors.append(_nn.Parameter(gt, requires_grad=False) if is_param else gt)
            ev = torch.cuda.Event()
            ev.record(prefetch_stream)
        gpu_slots[idx] = (gpu_tensors, ev)

    def _activate_block(idx: int) -> None:
        if not do_stream or idx in resident_indices:
            return
        if idx not in gpu_slots:
            _prefetch_block(idx)
        gpu_tensors, ev = gpu_slots[idx]
        cur_stream = torch.cuda.current_stream()
        cur_stream.wait_event(ev)
        for (m, is_param, name, _), gt in zip(pinned_snapshots[idx], gpu_tensors):
            gt.record_stream(cur_stream)
            if is_param:
                m._parameters[name] = gt
            else:
                m._buffers[name] = gt
        stats["blocks_streamed"] += 1

    def _release_block(idx: int) -> None:
        if not do_stream or idx in resident_indices:
            return
        for m, is_param, name, orig_t in pinned_snapshots[idx]:
            if is_param:
                m._parameters[name] = orig_t
            else:
                m._buffers[name] = orig_t
        for pm in packed_mods_per_layer[idx]:
            if hasattr(pm, "clear_runtime_cache"):
                pm.clear_runtime_cache()
            else:
                pm._cached_dt = None
                pm._cached_scale = None
                pm._cached_scale_factor = None
                pm._cached_bias = None
                pm._cached_fp8_sb = None
                pm._cached_fp8_inv = None
                pm._cached_w_fp8_t = None
                pm._fast_path = -1
        gpu_slots.pop(idx, None)

    def _identity_layer(unified: Any, *args: Any, **kwargs: Any) -> Any:
        return unified

    def _layer0_wrap(unified: Any, *args: Any, **kwargs: Any) -> Any:
        step_idx = int(state["step_idx"])
        can_skip = (
            threshold > 0.0
            and step_idx >= min_skip_step
            and step_idx < max(2, int(total_steps) - 1)
            and int(state["consec_skips"]) == 0
            and state["prev_r0"] is not None
            and state["cached_deep"] is not None
        )
        _activate_block(0)
        # v0.6.4: Overlap PCIe prefetch of the first non-resident block (e.g. block 25) with all 25 resident blocks!
        if do_stream and not can_skip:
            _prefetch_block(first_stream_idx if first_stream_idx >= 0 else 1)
        h0 = orig_layers[0](unified, *args, **kwargs)
        _release_block(0)
        r0 = h0 - unified
        stats["steps_total"] += 1
        state["step_idx"] = step_idx + 1
        prev_r0 = state["prev_r0"]
        cached_deep = state["cached_deep"]
        if (
            can_skip
            and prev_r0 is not None
            and cached_deep is not None
            and r0.shape == prev_r0.shape
            and h0.shape == cached_deep.shape
        ):
            rel = float(((r0 - prev_r0).abs().mean() / prev_r0.abs().mean().clamp_min(1e-6)).item())
            if rel <= float(threshold):
                state["skip"] = True
                state["consec_skips"] = int(state["consec_skips"]) + 1
                stats["steps_cached"] += 1
                prev_deep = state["prev_cached_deep"]
                prev2_deep = state["prev_prev_cached_deep"]
                if prev_deep is not None and prev_deep.shape == cached_deep.shape:
                    d1 = cached_deep - prev_deep
                    if prev2_deep is not None and prev2_deep.shape == cached_deep.shape:
                        # v0.6.5: 2nd-order TaylorSeer polynomial compensation (d1 + 0.15*d2)
                        d2 = d1 - (prev_deep - prev2_deep)
                        pred_deep = cached_deep + 0.45 * d1 + 0.15 * d2
                    else:
                        pred_deep = cached_deep + 0.45 * d1
                else:
                    pred_deep = cached_deep
                if do_stream and (step_idx + 1) < int(total_steps):
                    _prefetch_block(0)
                return h0 + pred_deep
        state["skip"] = False
        state["consec_skips"] = 0
        state["step_h0"] = h0
        state["step_r0"] = r0
        if do_stream:
            _prefetch_block(1)
        return h0

    def _make_mid_wrap(idx: int):
        def _mid_wrap(unified: Any, *args: Any, **kwargs: Any) -> Any:
            if state["skip"]:
                return unified
            if do_stream:
                _prefetch_block(idx + 1)
                _activate_block(idx)
            out = orig_layers[idx](unified, *args, **kwargs)
            if do_stream:
                _release_block(idx)
            return out

        return _mid_wrap

    def _last_layer_wrap(unified: Any, *args: Any, **kwargs: Any) -> Any:
        if state["skip"]:
            return unified
        if do_stream:
            _activate_block(num_layers - 1)
            # v0.5.0: Overlap PCIe prefetch of block 0 for next step with final block compute of current step!
            if int(state["step_idx"]) < int(total_steps):
                _prefetch_block(0)
        h_end = orig_layers[num_layers - 1](unified, *args, **kwargs)
        if do_stream:
            _release_block(num_layers - 1)
        if state["step_h0"] is not None and h_end.shape == state["step_h0"].shape:
            if int(state["step_idx"]) >= int(total_steps):
                # v0.6.7: Free TaylorSeer latent history + FP8 act cache BEFORE VAE decode starts (-150..250 MB VRAM!)
                state["prev_prev_cached_deep"] = None
                state["prev_cached_deep"] = None
                state["cached_deep"] = None
                state["prev_r0"] = None
                try:
                    from nexus_simple.runtimes.packed_layers import clear_fp8_activation_cache

                    clear_fp8_activation_cache()
                except Exception:
                    pass
            else:
                state["prev_prev_cached_deep"] = state["prev_cached_deep"]
                state["prev_cached_deep"] = state["cached_deep"]
                state["cached_deep"] = (h_end - state["step_h0"]).detach()
                state["prev_r0"] = state["step_r0"].detach()
        state["step_h0"] = None
        state["step_r0"] = None
        return h_end

    mid_wrappers = [_make_mid_wrap(i) for i in range(1, num_layers - 1)] if do_stream else None
    if do_stream:
        _prefetch_block(0)

    class _CachedLayerSequence(_nn.Module):
        def __init__(self, wrapped: Any) -> None:
            super().__init__()
            self._orig = wrapped

        def __len__(self) -> int:
            return num_layers

        def __iter__(self):
            yield _layer0_wrap
            for idx in range(1, num_layers - 1):
                if state["skip"]:
                    yield _identity_layer
                elif mid_wrappers is not None:
                    yield mid_wrappers[idx - 1]
                else:
                    yield orig_layers[idx]
            yield _last_layer_wrap

    transformer._modules["layers"] = _CachedLayerSequence(orig_layers)
    try:
        yield stats
    finally:
        if do_stream:
            for idx in list(gpu_slots.keys()):
                _release_block(idx)
            gpu_slots.clear()
            for idx in list(resident_indices):
                for m, is_param, name, orig_t in pinned_snapshots[idx]:
                    if is_param:
                        m._parameters[name] = orig_t
                    else:
                        m._buffers[name] = orig_t
                for pm in packed_mods_per_layer[idx]:
                    if hasattr(pm, "clear_runtime_cache"):
                        pm.clear_runtime_cache()
            resident_indices.clear()
        transformer._modules["layers"] = orig_layers
        state.clear()
        try:
            from nexus_simple.runtimes.packed_layers import clear_fp8_activation_cache

            clear_fp8_activation_cache()
        except Exception:
            pass


class HeavyZImageSession:
    """GPU-resident quantized Z-Image-Turbo session backed by NexusSimple slabs & NexusMemory."""

    def __init__(
        self,
        model_dir: str | Path = DEFAULT_Z_IMAGE_DIR,
        *,
        profile: str = "zero",
        quant_bits: int | None = None,
        quant_mode: str | None = None,
        group_size: int | None = None,
        io_chunk_bytes: int | None = None,
        min_numel: int | None = None,
        mse_scale_opt: bool | None = None,
        double_quant: bool | None = None,
        adaptive_sensitivity: bool | None = None,
        vae_offload: bool | None = None,
        vae_tiling: bool | None = None,
        vae_slicing: bool | None = None,
        allow_tf32: bool | None = None,
        max_vram_gb: float | None = None,
        max_ram_gb: float | None = None,
        cache_dir: str | Path = DEFAULT_SLAB_CACHE_DIR,
        use_slab_cache: bool = True,
    ) -> None:
        self.model_dir = Path(model_dir)
        overrides: dict[str, Any] = {}
        if quant_bits is not None:
            overrides["quant_bits"] = int(quant_bits)
            if quant_mode is None:
                overrides["quant_mode"] = f"int{int(quant_bits)}"
        if quant_mode is not None:
            overrides["quant_mode"] = str(quant_mode)
        if group_size is not None:
            overrides["group_size"] = int(group_size)
        if io_chunk_bytes is not None:
            overrides["io_chunk_bytes"] = int(io_chunk_bytes)
        if min_numel is not None:
            overrides["min_numel"] = int(min_numel)
        if mse_scale_opt is not None:
            overrides["mse_scale_opt"] = bool(mse_scale_opt)
        if double_quant is not None:
            overrides["double_quant"] = bool(double_quant)
        if adaptive_sensitivity is not None:
            overrides["adaptive_sensitivity"] = bool(adaptive_sensitivity)
        if vae_offload is not None:
            overrides["vae_offload"] = bool(vae_offload)
        if vae_tiling is not None:
            overrides["vae_tiling"] = bool(vae_tiling)
        if vae_slicing is not None:
            overrides["vae_slicing"] = bool(vae_slicing)
        if allow_tf32 is not None:
            overrides["allow_tf32"] = bool(allow_tf32)
        if max_vram_gb is not None:
            overrides["max_vram_gb"] = float(max_vram_gb)
        if max_ram_gb is not None:
            overrides["max_ram_gb"] = float(max_ram_gb)

        self.resource_profile = resolve_resource_profile(profile, **overrides)
        self.quant_bits = int(self.resource_profile.quant_bits)
        self.quant_mode = str(self.resource_profile.quant_mode)
        self.group_size = int(self.resource_profile.group_size)
        self.io_chunk_bytes = int(self.resource_profile.io_chunk_bytes)
        self.min_numel = int(self.resource_profile.min_numel)
        self.vae_offload = bool(self.resource_profile.vae_offload)
        self.allow_tf32 = bool(self.resource_profile.allow_tf32)
        self.cache_dir = Path(cache_dir)
        self.use_slab_cache = bool(use_slab_cache)

        self.prompt_cache = NexusPromptEmbedCache(self.cache_dir)
        self.transformer: Any = None
        self.vae: Any = None
        self.scheduler: Any = None
        self.tokenizer: Any = None
        self._cached_te: Any = None
        self._pipes: dict[str, Any] = {}
        self.load_telemetry: dict[str, Any] = {}

    @property
    def transformer_slab_path(self) -> Path:
        scheme = self.resource_profile.quant_scheme
        if self.quant_mode == "fp8" or scheme == "fp8":
            tag = "fp8"
        elif self.quant_mode == "int8" and self.group_size == 64:
            tag = "int8"
        elif self.quant_mode == "int4" and self.group_size == 64 and scheme == "minmax":
            tag = "int4"
        else:
            tag = f"{self.quant_mode}_{scheme}_g{self.group_size}"
            if self.resource_profile.double_quant:
                tag += "_dq"
        oc = int(getattr(self.resource_profile, "outlier_cols", 0))
        if oc > 0 and self.quant_bits < 8:
            tag += f"_oc{oc}"
        return self.cache_dir / "slabs" / f"{self.model_dir.name}_transformer_{tag}.nxsb"

    @property
    def text_encoder_slab_path(self) -> Path:
        return self.cache_dir / "slabs" / f"{self.model_dir.name}_text_encoder_nf4_dq.nxsb"

    def encode_prompts(self, prompts: Sequence[str], *, max_sequence_length: int = 512) -> tuple[list[list[Any]], dict[str, Any]]:
        """Return prompt_embeds for each prompt, loading Qwen3 ONLY on cache misses and freeing it immediately."""
        import torch

        t0 = time.perf_counter()
        results: list[list[Any] | None] = [None] * len(prompts)
        missing_idx: list[int] = []
        cache_hits = 0
        for idx, p in enumerate(prompts):
            cached = self.prompt_cache.get(str(self.model_dir), p, max_sequence_length=max_sequence_length)
            if cached is not None:
                results[idx] = cached
                cache_hits += 1
            else:
                missing_idx.append(idx)

        if missing_idx:
            from transformers import AutoConfig, AutoModel, AutoTokenizer

            tok = self.tokenizer
            if tok is None:
                tok = AutoTokenizer.from_pretrained(str(self.model_dir / "tokenizer"))
                self.tokenizer = tok

            # v0.3.0: Persistent 4-bit NF4+DQ Qwen3 .nxsb slab (~2.1 GB vs 8.0 GB BF16 -> 4x less SSD/RAM, 4x faster cold prompts)
            te_slab = self.text_encoder_slab_path
            te_meta = te_slab.with_suffix(te_slab.suffix + ".meta.json")
            te_dev = "cpu"
            if torch.cuda.is_available():
                free_vram, _ = torch.cuda.mem_get_info()
                # v0.5.3: Keep >= 2.0 GB VRAM free even while staging the 2.1 GB Qwen3-4B text encoder
                if free_vram >= int(4.2 * (1024 ** 3)):
                    te_dev = "cuda"

            # v0.5.7 (#4): Reuse RAM-resident quantized Qwen3-4B text encoder on cache misses (-3.5s/prompt!)
            te = self._cached_te
            if te is not None:
                te.to(te_dev)
            elif self.use_slab_cache and te_slab.is_file() and te_meta.is_file():
                from accelerate import init_empty_weights

                te_cfg = AutoConfig.from_pretrained(str(self.model_dir / "text_encoder"))
                with init_empty_weights():
                    te = AutoModel.from_config(te_cfg)
                load_packed_module_slab(
                    te,
                    te_slab,
                    target_device=te_dev,
                    use_pinned_bus=(te_dev == "cuda"),
                    io_chunk_bytes=self.io_chunk_bytes,
                )
            else:
                te = AutoModel.from_pretrained(
                    str(self.model_dir / "text_encoder"),
                    dtype=torch.bfloat16,
                    low_cpu_mem_usage=True,
                )
                quantize_module_to_device(
                    te,
                    bits=4,
                    quant_mode="int4",
                    quant_scheme="nf4",
                    min_numel=4096,
                    group_size=128,
                    double_quant=True,
                    quant_device="cuda" if te_dev == "cuda" else "cpu",
                    target_device=te_dev,
                    keep_dtype="bfloat16",
                )
                if self.use_slab_cache:
                    save_packed_module_slab(
                        te,
                        te_slab,
                        extra_meta={"model_name": self.model_dir.name, "component": "text_encoder", "quant": "nf4_dq"},
                    )
            te.eval()

            try:
                with torch.inference_mode():
                    for idx in missing_idx:
                        p = prompts[idx]
                        chat_txt = tok.apply_chat_template(
                            [{"role": "user", "content": p}],
                            tokenize=False,
                            add_generation_prompt=True,
                            enable_thinking=True,
                        )
                        # v0.5.1: Causal right-padded Qwen3 does not need max_length=512 dummy padding (5-10x faster, ~800 MB less activation VRAM)
                        inputs = tok(
                            [chat_txt],
                            padding=False,
                            max_length=max_sequence_length,
                            truncation=True,
                            return_tensors="pt",
                        )
                        input_ids = inputs.input_ids.to(te_dev)
                        mask = inputs.attention_mask.to(te_dev).bool()
                        hidden = te(
                            input_ids=input_ids,
                            attention_mask=mask,
                            output_hidden_states=True,
                        ).hidden_states[-2]
                        emb = [hidden[0][mask[0]].detach().cpu()]
                        del input_ids, mask, hidden
                        self.prompt_cache.put(str(self.model_dir), p, emb, max_sequence_length=max_sequence_length)
                        results[idx] = emb
            finally:
                # Keep quantized Qwen3-4B (2.1 GB) in CPU RAM ONLY when max_ram_gb is unset and >= 10 GB RAM is free
                keep_te = False
                if getattr(self.resource_profile, "max_ram_gb", None) is None:
                    try:
                        from nexus_simple.runtimes.bus_io import get_safe_memory_budgets

                        if get_safe_memory_budgets(reserve_ram_gb=4.0)["ram_avail_gb"] >= 10.0:
                            keep_te = True
                    except Exception:
                        pass
                if keep_te:
                    te.to("cpu")
                    self._cached_te = te
                else:
                    self._cached_te = None
                    del te
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if not keep_te:
                    from .heavy_bridge import _trim_process_ram

                    _trim_process_ram()

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return [r for r in results if r is not None], {
            "prompt_cache_hits": cache_hits,
            "prompt_cache_misses": len(missing_idx),
            "prompt_encode_ms": elapsed_ms,
        }

    def ensure_loaded(self) -> dict[str, Any]:
        """Load quantized transformer + bfloat16 VAE + scheduler onto CUDA (preferring .nxsb MappedSlab)."""
        import torch
        from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler, ZImageTransformer2DModel

        if self.transformer is not None and self.vae is not None and self.scheduler is not None:
            return self.load_telemetry

        if torch.cuda.is_available():
            max_vram = getattr(self.resource_profile, "max_vram_gb", None)
            total_vram_gb = float(torch.cuda.get_device_properties(0).total_memory) / (1024.0 ** 3)
            if max_vram is not None and 0.0 < float(max_vram) < total_vram_gb:
                frac = max(0.05, min(0.95, float(max_vram) / total_vram_gb))
                try:
                    torch.cuda.set_per_process_memory_fraction(frac)
                except Exception:
                    pass
            else:
                try:
                    torch.cuda.set_per_process_memory_fraction(1.0)
                except Exception:
                    pass
            torch.backends.cuda.matmul.allow_tf32 = bool(self.allow_tf32)
            torch.backends.cudnn.allow_tf32 = bool(self.allow_tf32)
            # Disable cuDNN benchmark under strict VRAM caps to prevent 10+ GB scratch workspace spikes
            torch.backends.cudnn.benchmark = bool(self.resource_profile.cudnn_benchmark and max_vram is None)
            if hasattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction"):
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
            if hasattr(torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction"):
                torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
            if hasattr(torch.backends.cuda, "enable_flash_sdp"):
                torch.backends.cuda.enable_flash_sdp(True)
            if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
                torch.backends.cuda.enable_mem_efficient_sdp(True)

        t0 = time.perf_counter()
        self.scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(str(self.model_dir / "scheduler"))
        vae_init_dev = "cpu" if self.vae_offload else "cuda"
        self.vae = AutoencoderKL.from_pretrained(
            str(self.model_dir / "vae"),
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        ).to(vae_init_dev, dtype=torch.bfloat16)
        if hasattr(self.vae, "enable_slicing"):
            self.vae.enable_slicing()
        if self.resource_profile.vae_tiling and hasattr(self.vae, "enable_tiling"):
            self.vae.enable_tiling()
            max_v = getattr(self.resource_profile, "max_vram_gb", None)
            if max_v is not None:
                # v0.6.8: Strict 512px VAE tiling inside <= 4.5 GB caps (nano:hq) prevents +288 MB upsample OOM!
                tile_px = 768 if float(max_v) > 4.5 else (512 if float(max_v) >= 3.0 else 384)
                self.vae.tile_sample_min_size = tile_px
                self.vae.tile_latent_min_size = tile_px // 8
        self.vae.eval()
        if self.vae_offload and torch.cuda.is_available():
            # v0.6.8: Pinned CPU VAE weights + non_blocking DMA staging (-DMA copy time, keeps VAE on CPU during DiT!)
            if getattr(self.resource_profile, "max_ram_gb", None) is None:
                try:
                    from nexus_simple.runtimes.packed_layers import pin_module_tensors

                    pin_module_tensors(self.vae)
                except Exception:
                    pass
            _orig_encode = self.vae.encode
            _orig_decode = self.vae.decode

            def _offloaded_encode(x: Any, *args: Any, **kwargs: Any):
                self.vae.to("cuda", dtype=torch.bfloat16, non_blocking=True)
                try:
                    return _orig_encode(x.to("cuda", dtype=torch.bfloat16, non_blocking=True), *args, **kwargs)
                finally:
                    self.vae.to("cpu")
                    torch.cuda.empty_cache()

            def _offloaded_decode(z: Any, *args: Any, **kwargs: Any):
                torch.cuda.empty_cache()
                self.vae.to("cuda", dtype=torch.bfloat16, non_blocking=True)
                try:
                    return _orig_decode(z.to("cuda", dtype=torch.bfloat16, non_blocking=True), *args, **kwargs)
                finally:
                    self.vae.to("cpu")
                    torch.cuda.empty_cache()

            self.vae.encode = _offloaded_encode  # type: ignore[method-assign]
            self.vae.decode = _offloaded_decode  # type: ignore[method-assign]

        slab_p = self.transformer_slab_path
        meta_p = slab_p.with_suffix(slab_p.suffix + ".meta.json")
        slab_hit = bool(self.use_slab_cache and slab_p.is_file() and meta_p.is_file())

        if slab_hit:
            from accelerate import init_empty_weights

            cfg = ZImageTransformer2DModel.load_config(str(self.model_dir / "transformer"))
            with init_empty_weights():
                empty_tr = ZImageTransformer2DModel.from_config(cfg)
            stream_mode = bool(getattr(self.resource_profile, "stream_blocks", False))
            zero_copy_ram = bool(stream_mode and getattr(self.resource_profile, "max_ram_gb", None) is not None)
            slab_stats = load_packed_module_slab(
                empty_tr,
                slab_p,
                target_device="cpu" if stream_mode else "cuda",
                use_pinned_bus=not stream_mode,
                mmap_zero_copy=zero_copy_ram,
                io_chunk_bytes=self.io_chunk_bytes,
            )
            self.transformer = empty_tr.eval()
            fused_swiglu = 0
            fused_qkv = 0
            if (self.quant_mode in ("fp8", "mixed") or self.resource_profile.quant_scheme == "fp8") and not zero_copy_ram:
                from nexus_simple.runtimes.packed_layers import fuse_fp8_qkv, fuse_fp8_swiglu

                fused_swiglu = fuse_fp8_swiglu(self.transformer)
                fused_qkv = fuse_fp8_qkv(self.transformer)
            if stream_mode:
                from nexus_simple.runtimes.packed_layers import pin_module_tensors

                for pname, p in list(self.transformer.named_parameters(recurse=False)):
                    self.transformer._parameters[pname] = torch.nn.Parameter(p.to("cuda"), requires_grad=False)
                for bname, b in list(self.transformer.named_buffers(recurse=False)):
                    if b is not None:
                        self.transformer._buffers[bname] = b.to("cuda")
                for child_name, child_mod in self.transformer.named_children():
                    if child_name == "layers":
                        if not zero_copy_ram:
                            pin_module_tensors(child_mod)
                    else:
                        child_mod.to("cuda")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            from .heavy_bridge import _trim_process_ram

            _trim_process_ram()
            self.load_telemetry = {
                "source": "nexus_mapped_slab",
                "profile": self.resource_profile.name,
                "quant_mode": self.quant_mode,
                "quant_bits": self.quant_bits,
                "group_size": self.group_size,
                "stream_blocks": stream_mode,
                "slab_hit": True,
                "slab_path": str(slab_p),
                "packed_bytes": slab_stats["packed_bytes"],
                "fused_swiglu": fused_swiglu,
                "fused_qkv": fused_qkv,
                "load_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "ssd_to_ram_ms": slab_stats["ssd_to_ram_ms"],
                "ram_to_vram_ms": slab_stats["ram_to_vram_ms"],
            }
        else:
            tr = ZImageTransformer2DModel.from_pretrained(
                str(self.model_dir / "transformer"),
                dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
            )
            stream_mode = bool(getattr(self.resource_profile, "stream_blocks", False))
            q_stats = quantize_module_to_device(
                tr,
                bits=self.quant_bits,
                quant_mode=self.quant_mode,
                quant_scheme=self.resource_profile.quant_scheme,
                sensitive_bits=self.resource_profile.sensitive_bits,
                min_numel=self.min_numel,
                group_size=self.group_size,
                mse_scale_opt=self.resource_profile.mse_scale_opt,
                double_quant=self.resource_profile.double_quant,
                adaptive_sensitivity=self.resource_profile.adaptive_sensitivity,
                sensitivity_threshold=self.resource_profile.sensitivity_threshold,
                fp8_compute=self.resource_profile.fp8_compute,
                outlier_cols=int(getattr(self.resource_profile, "outlier_cols", 0)),
                quant_device="cuda",
                target_device="cpu" if stream_mode else "cuda",
                keep_dtype="bfloat16",
            )
            self.transformer = tr.eval()
            save_ms = 0.0
            if self.use_slab_cache:
                s_info = save_packed_module_slab(
                    self.transformer,
                    slab_p,
                    extra_meta={
                        "model_name": self.model_dir.name,
                        "quant_mode": self.quant_mode,
                        "quant_bits": self.quant_bits,
                        "group_size": self.group_size,
                    },
                )
                save_ms = float(s_info["elapsed_ms"])
            fused_swiglu = 0
            fused_qkv = 0
            if self.quant_mode == "fp8" or self.resource_profile.quant_scheme == "fp8":
                from nexus_simple.runtimes.packed_layers import fuse_fp8_qkv, fuse_fp8_swiglu

                fused_swiglu = fuse_fp8_swiglu(self.transformer)
                fused_qkv = fuse_fp8_qkv(self.transformer)
            if stream_mode:
                from nexus_simple.runtimes.packed_layers import pin_module_tensors

                for pname, p in list(self.transformer.named_parameters(recurse=False)):
                    self.transformer._parameters[pname] = torch.nn.Parameter(p.to("cuda"), requires_grad=False)
                for bname, b in list(self.transformer.named_buffers(recurse=False)):
                    if b is not None:
                        self.transformer._buffers[bname] = b.to("cuda")
                for child_name, child_mod in self.transformer.named_children():
                    if child_name == "layers":
                        pin_module_tensors(child_mod)
                    else:
                        child_mod.to("cuda")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            self.load_telemetry = {
                "source": "pretrained_quantized",
                "profile": self.resource_profile.name,
                "quant_mode": self.quant_mode,
                "quant_bits": self.quant_bits,
                "group_size": self.group_size,
                "stream_blocks": stream_mode,
                "fused_swiglu": fused_swiglu,
                "slab_hit": False,
                "slab_path": str(slab_p) if self.use_slab_cache else None,
                "raw_bytes": q_stats["raw_bytes"],
                "packed_bytes": q_stats["packed_bytes"],
                "compression_ratio": q_stats["compression_ratio"],
                "quant_ms": q_stats["elapsed_ms"],
                "slab_save_ms": save_ms,
                "load_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        return self.load_telemetry

    def get_pipeline(self, mode: str):
        """Return a lightweight diffusers pipeline view sharing GPU-resident transformer + vae + scheduler."""
        import torch
        from diffusers import ZImageImg2ImgPipeline, ZImageInpaintPipeline, ZImagePipeline

        self.ensure_loaded()
        # Keep VAE strictly aligned with bfloat16 prompt_embeds (v0.5.1: respect vae_offload so VAE stays on CPU during DiT!)
        if not self.vae_offload:
            vae_p = next(self.vae.parameters(), None)
            if vae_p is None or vae_p.device.type != "cuda" or vae_p.dtype != torch.bfloat16:
                self.vae.to(device="cuda", dtype=torch.bfloat16)

        if mode in self._pipes:
            return self._pipes[mode]

        cls = {
            "txt2img": ZImagePipeline,
            "img2img": ZImageImg2ImgPipeline,
            "inpaint": ZImageInpaintPipeline,
        }[mode]
        pipe = cls(
            scheduler=self.scheduler,
            vae=self.vae,
            text_encoder=None,
            tokenizer=None,
            transformer=self.transformer,
        )
        self._pipes[mode] = pipe
        return pipe


def get_heavy_zimage_session(
    model_dir: str | Path = DEFAULT_Z_IMAGE_DIR,
    *,
    profile: str = "zero",
    quant_bits: int | None = None,
    quant_mode: str | None = None,
    group_size: int | None = None,
    io_chunk_bytes: int | None = None,
    min_numel: int | None = None,
    mse_scale_opt: bool | None = None,
    vae_offload: bool | None = None,
    vae_tiling: bool | None = None,
    vae_slicing: bool | None = None,
    allow_tf32: bool | None = None,
    max_vram_gb: float | None = None,
    max_ram_gb: float | None = None,
    cache_dir: str | Path = DEFAULT_SLAB_CACHE_DIR,
    use_slab_cache: bool = True,
) -> HeavyZImageSession:
    mdir = Path(model_dir)
    cdir = Path(cache_dir)
    probe = resolve_resource_profile(
        profile,
        **{
            k: v
            for k, v in {
                "quant_bits": quant_bits,
                "quant_mode": quant_mode or (f"int{int(quant_bits)}" if quant_bits is not None else None),
                "group_size": group_size,
                "io_chunk_bytes": io_chunk_bytes,
                "min_numel": min_numel,
                "mse_scale_opt": mse_scale_opt,
                "vae_offload": vae_offload,
                "vae_tiling": vae_tiling,
                "vae_slicing": vae_slicing,
                "allow_tf32": allow_tf32,
                "max_vram_gb": max_vram_gb,
                "max_ram_gb": max_ram_gb,
            }.items()
            if v is not None
        },
    )
    key = (
        str(mdir),
        probe.quant_mode,
        probe.quant_scheme,
        probe.quant_bits,
        probe.group_size,
        int(getattr(probe, "outlier_cols", 0)),
        probe.stream_blocks,
        probe.max_vram_gb,
        probe.max_ram_gb,
        probe.vae_offload,
        probe.vae_tiling,
        probe.vae_slicing,
        str(cdir),
    )
    if key not in _SESSION_CACHE:
        # v0.5.0: Evict prior GPU session cleanly before switching profiles so two DiTs never occupy VRAM together
        if _SESSION_CACHE:
            for old_sess in list(_SESSION_CACHE.values()):
                old_sess.transformer = None
                old_sess.vae = None
                old_sess._cached_te = None
                old_sess._pipes.clear()
            _SESSION_CACHE.clear()
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
        _SESSION_CACHE[key] = HeavyZImageSession(
            mdir,
            profile=profile,
            quant_bits=quant_bits,
            quant_mode=quant_mode,
            group_size=group_size,
            io_chunk_bytes=io_chunk_bytes,
            min_numel=min_numel,
            mse_scale_opt=mse_scale_opt,
            vae_offload=vae_offload,
            vae_tiling=vae_tiling,
            vae_slicing=vae_slicing,
            allow_tf32=allow_tf32,
            max_vram_gb=max_vram_gb,
            max_ram_gb=max_ram_gb,
            cache_dir=cdir,
            use_slab_cache=use_slab_cache,
        )
    return _SESSION_CACHE[key]


def run_z_image_inprocess(
    prompt: str,
    *,
    model_dir: str | Path = DEFAULT_Z_IMAGE_DIR,
    output_path: str | Path,
    width: int = 1024,
    height: int = 1024,
    steps: int = 9,
    guidance_scale: float = 0.0,
    seed: int = 42,
    base_image: str | Path | Any | None = None,
    references: str | Path | Sequence[str | Path | Any] | None = None,
    ref_blend: float = 0.22,
    mask_image: str | Path | Any | None = None,
    bbox: Sequence[float] | None = None,
    mask_shape: str = "ellipse",
    feather_ratio: float = 0.22,
    preserve_context: bool = True,
    detail_enhance: float = 0.0,
    grade: str | None = None,
    optics: bool = False,
    strength: float = 0.65,
    profile: str = "zero",
    quant_bits: int | None = None,
    quant_mode: str | None = None,
    group_size: int | None = None,
    io_chunk_bytes: int | None = None,
    min_numel: int | None = None,
    mse_scale_opt: bool | None = None,
    vae_offload: bool | None = None,
    vae_tiling: bool | None = None,
    vae_slicing: bool | None = None,
    allow_tf32: bool | None = None,
    max_vram_gb: float | None = None,
    max_ram_gb: float | None = None,
    cache_dir: str | Path = DEFAULT_SLAB_CACHE_DIR,
    use_slab_cache: bool = True,
    sequential_offload: bool = False,
) -> dict[str, Any]:
    """Execute Z-Image-Turbo on local CUDA GPU accelerated by NexusSimple PackedLinear + MappedSlab + NexusMemory."""
    import torch

    _ = sequential_offload  # kept for backwards API compatibility; quantized model fits natively in VRAM
    t0 = time.perf_counter()
    mdir = Path(model_dir)
    if not mdir.is_dir():
        raise FileNotFoundError(f"Z-Image-Turbo directory not found: {mdir}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available in current Python environment")

    w16, h16 = _round_dim16(int(width)), _round_dim16(int(height))
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    session = get_heavy_zimage_session(
        mdir,
        profile=profile,
        quant_bits=quant_bits,
        quant_mode=quant_mode,
        group_size=group_size,
        io_chunk_bytes=io_chunk_bytes,
        min_numel=min_numel,
        mse_scale_opt=mse_scale_opt,
        vae_offload=vae_offload,
        vae_tiling=vae_tiling,
        vae_slicing=vae_slicing,
        allow_tf32=allow_tf32,
        max_vram_gb=max_vram_gb,
        max_ram_gb=max_ram_gb,
        cache_dir=cache_dir,
        use_slab_cache=use_slab_cache,
    )
    if session.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = bool(
            session.resource_profile.cudnn_benchmark
            and getattr(session.resource_profile, "max_vram_gb", None) is None
        )

    # Stage 1: Preserve original scene context from NexusMemory + incorporate reference array/folder details
    effective_prompt = prompt
    recalled_context = False
    if preserve_context and base_image is not None and isinstance(base_image, (str, Path)):
        base_ctx = session.prompt_cache.get_scene_context(base_image)
        if base_ctx and base_ctx.strip().lower() not in prompt.strip().lower() and len(prompt) < len(base_ctx):
            effective_prompt = f"{prompt}, seamlessly replacing only the masked detail inside scene ({base_ctx})"
            recalled_context = True

    ref_stats = analyze_references(references, prompt_cache=session.prompt_cache) if references is not None else {"count": 0, "prompt_suffix": ""}
    if ref_stats.get("prompt_suffix"):
        effective_prompt = f"{effective_prompt}, {ref_stats['prompt_suffix']}"

    embeds_batch, prompt_stats = session.encode_prompts([effective_prompt])
    pe_gpu = [p.to("cuda", dtype=torch.bfloat16) for p in embeds_batch[0]]

    # Stage 2: Ensure quantized transformer + bfloat16 VAE are loaded
    load_stats = session.ensure_loaded()
    torch.cuda.reset_peak_memory_stats()
    t_gen0 = time.perf_counter()
    gen = torch.Generator("cuda").manual_seed(int(seed))
    infer_ctx = torch.inference_mode() if session.resource_profile.inference_mode else torch.no_grad()
    with infer_ctx, _dit_first_block_cache(
        session.transformer,
        threshold=float(getattr(session.resource_profile, "step_cache_threshold", 0.0)),
        total_steps=max(2, int(steps)),
        stream_blocks=bool(getattr(session.resource_profile, "stream_blocks", False)),
        max_vram_gb=getattr(session.resource_profile, "max_vram_gb", None),
        vae_offload=bool(session.vae_offload),
    ) as step_cache_stats:
        if base_image is not None and (mask_image is not None or bbox is not None):
            mode = "inpaint"
            init_im = _ensure_rgb_pil(base_image, (w16, h16))
            orig_np = _np.asarray(init_im, dtype=_np.float32) / 255.0
            if mask_image is not None:
                m_im = (
                    _PILImage.open(str(mask_image)).convert("L").resize((w16, h16))
                    if isinstance(mask_image, (str, Path))
                    else _PILImage.fromarray(
                        _np.clip(_np.asarray(mask_image, dtype=_np.float32) * 255.0, 0, 255).astype(_np.uint8),
                        mode="L",
                    ).resize((w16, h16))
                )
                m_arr = _np.asarray(m_im, dtype=_np.float32) / 255.0
            else:
                x0, y0, x1, y1 = [float(v) for v in bbox]  # type: ignore[misc]
                if max(abs(x0), abs(y0), abs(x1), abs(y1)) <= 1.05:
                    x0, x1 = x0 * w16, x1 * w16
                    y0, y1 = y0 * h16, y1 * h16
                x0_i, x1_i = max(0, min(w16 - 1, int(round(x0)))), max(0, min(w16, int(round(x1))))
                y0_i, y1_i = max(0, min(h16 - 1, int(round(y0)))), max(0, min(h16, int(round(y1))))
                m_arr = _np.zeros((h16, w16), dtype=_np.float32)
                if str(mask_shape).lower() == "ellipse":
                    yy, xx = _np.ogrid[:h16, :w16]
                    cx = 0.5 * (x0_i + x1_i)
                    cy = 0.5 * (y0_i + y1_i)
                    rx = max(1.0, 0.5 * (x1_i - x0_i))
                    ry = max(1.0, 0.5 * (y1_i - y0_i))
                    dist = _np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
                    fr = max(0.02, min(0.50, float(feather_ratio)))
                    core_r = 1.0 - fr
                    # Core 1.0 inside r<=core_r, smooth cosine feather to 0.0 at r=1.0, strict 0.0 outside
                    m_arr = _np.where(
                        dist <= core_r,
                        1.0,
                        _np.where(dist < 1.0, 0.5 * (1.0 + _np.cos(_np.pi * (dist - core_r) / fr)), 0.0),
                    ).astype(_np.float32)
                else:
                    yy, xx = _np.mgrid[0:h16, 0:w16].astype(_np.float32)
                    hard = _np.zeros((h16, w16), dtype=_np.float32)
                    hard[y0_i:y1_i, x0_i:x1_i] = 1.0
                    fr = max(0.02, min(0.50, float(feather_ratio)))
                    pad_x = max(3.0, (x1_i - x0_i) * fr)
                    pad_y = max(3.0, (y1_i - y0_i) * fr)
                    ix = _np.clip(_np.minimum(xx - x0_i, x1_i - 1 - xx) / pad_x, 0.0, 1.0)
                    iy = _np.clip(_np.minimum(yy - y0_i, y1_i - 1 - yy) / pad_y, 0.0, 1.0)
                    t_ramp = _np.minimum(ix, iy)
                    m_arr = (hard * 0.5 * (1.0 - _np.cos(_np.pi * t_ramp))).astype(_np.float32)
                m_im = _PILImage.fromarray((m_arr * 255.0).clip(0, 255).astype(_np.uint8), mode="L")

            pipe = session.get_pipeline("inpaint")
            guided_init = (
                harmonize_image_with_references(init_im, ref_stats, mask_arr=m_arr, blend=float(ref_blend))
                if ref_stats.get("count")
                else init_im
            )
            result_im = pipe(
                prompt=None,
                prompt_embeds=pe_gpu,
                image=guided_init,
                mask_image=m_im,
                strength=float(strength),
                height=h16,
                width=w16,
                num_inference_steps=max(2, int(steps)),
                guidance_scale=float(guidance_scale),
                generator=gen,
            ).images[0].convert("RGB")
            res_np = _apply_native_postprocess(
                _np.asarray(result_im, dtype=_np.float32) / 255.0,
                detail_enhance=detail_enhance,
                grade=grade,
                optics=optics,
            )
            outer = m_arr > 0.02
            alpha = m_arr.copy()
            for _ in range(3):
                alpha = alpha * 0.5 + (
                    _np.roll(alpha, -1, 0) + _np.roll(alpha, 1, 0) + _np.roll(alpha, -1, 1) + _np.roll(alpha, 1, 1)
                ) * 0.125
            alpha = alpha * outer
            a3 = alpha[..., None]
            blended = _np.clip(orig_np * (1.0 - a3) + res_np * a3, 0.0, 1.0)
            blended[~outer] = orig_np[~outer]
            max_out = float(_np.max(_np.abs(blended[~outer] - orig_np[~outer]))) if bool(_np.any(~outer)) else 0.0
            preserved_ratio = round(float(_np.sum(~outer)) / max(1, w16 * h16), 4)
            final_np = blended
            _PILImage.fromarray((final_np * 255.0 + 0.5).clip(0, 255).astype(_np.uint8), mode="RGB").save(str(out_p))
        elif base_image is not None:
            mode = "img2img"
            init_im = _ensure_rgb_pil(base_image, (w16, h16))
            guided_init = (
                harmonize_image_with_references(init_im, ref_stats, blend=float(ref_blend))
                if ref_stats.get("count")
                else init_im
            )
            pipe = session.get_pipeline("img2img")
            result_im = pipe(
                prompt=None,
                prompt_embeds=pe_gpu,
                image=guided_init,
                strength=float(strength),
                height=h16,
                width=w16,
                num_inference_steps=max(2, int(steps)),
                guidance_scale=float(guidance_scale),
                generator=gen,
            ).images[0].convert("RGB")
            final_np = _apply_native_postprocess(
                _np.asarray(result_im, dtype=_np.float32) / 255.0,
                detail_enhance=detail_enhance,
                grade=grade,
                optics=optics,
            )
            _PILImage.fromarray((final_np * 255.0 + 0.5).clip(0, 255).astype(_np.uint8), mode="RGB").save(str(out_p))
            session.prompt_cache.save_scene_context(out_p, prompt)
            max_out = None
            preserved_ratio = 0.0
        else:
            mode = "txt2img"
            pipe = session.get_pipeline("txt2img")
            result_im = pipe(
                prompt=None,
                prompt_embeds=pe_gpu,
                height=h16,
                width=w16,
                num_inference_steps=max(2, int(steps)),
                guidance_scale=float(guidance_scale),
                generator=gen,
            ).images[0].convert("RGB")
            del pe_gpu
            final_np = _apply_native_postprocess(
                _np.asarray(result_im, dtype=_np.float32) / 255.0,
                detail_enhance=detail_enhance,
                grade=grade,
                optics=optics,
            )
            _PILImage.fromarray((final_np * 255.0 + 0.5).clip(0, 255).astype(_np.uint8), mode="RGB").save(str(out_p))
            session.prompt_cache.save_scene_context(out_p, prompt)
            max_out = None
            preserved_ratio = 0.0

    q_metrics = _compute_quality_metrics(final_np)
    gen_ms = round((time.perf_counter() - t_gen0) * 1000.0, 2)
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    vram_alloc_gb = round(float(torch.cuda.memory_allocated()) / 1e9, 3)
    vram_peak_gb = round(float(torch.cuda.max_memory_allocated()) / 1e9, 3)
    session.prompt_cache.record_generation({
        "mode": mode,
        "profile": session.resource_profile.name,
        "prompt": prompt[:160],
        "parent": str(base_image) if isinstance(base_image, (str, Path)) else None,
        "image_path": str(out_p),
        "gen_ms": gen_ms,
        "sharpness": q_metrics["sharpness"],
        "max_outside_diff": max_out,
        "references_used": int(ref_stats.get("count", 0)),
    })
    return {
        "kind": "z_image_turbo_nexus",
        "mode": mode,
        "profile": session.resource_profile.name,
        "quant_mode": session.quant_mode,
        "group_size": session.group_size,
        "model_dir": str(mdir),
        "device": str(torch.cuda.get_device_name(0)),
        "quant_bits": session.quant_bits,
        "width": w16,
        "height": h16,
        "steps": int(steps),
        "seed": int(seed),
        "gen_ms": gen_ms,
        "wall_ms": wall_ms,
        "vram_allocated_gb": vram_alloc_gb,
        "vram_peak_gb": vram_peak_gb,
        "preserved_ratio": preserved_ratio,
        "max_outside_diff": max_out,
        "context_recalled": recalled_context,
        "references_used": int(ref_stats.get("count", 0)),
        "step_cache": step_cache_stats,
        "quality_metrics": q_metrics,
        "image_path": str(out_p),
        "nexus_bridge": {
            **prompt_stats,
            **load_stats,
        },
    }


def generate_with_z_image_turbo(
    prompt: str,
    *,
    model_dir: str | Path = DEFAULT_Z_IMAGE_DIR,
    output_path: str | Path,
    width: int = 1024,
    height: int = 1024,
    steps: int = 9,
    guidance_scale: float = 0.0,
    seed: int = 42,
    base_image: str | Path | Any | None = None,
    references: str | Path | Sequence[str | Path | Any] | None = None,
    ref_blend: float = 0.22,
    mask_image: str | Path | Any | None = None,
    bbox: Sequence[float] | None = None,
    mask_shape: str = "ellipse",
    feather_ratio: float = 0.22,
    preserve_context: bool = True,
    detail_enhance: float = 0.0,
    grade: str | None = None,
    optics: bool = False,
    strength: float = 0.65,
    profile: str = "zero",
    quant_bits: int | None = None,
    quant_mode: str | None = None,
    group_size: int | None = None,
    io_chunk_bytes: int | None = None,
    min_numel: int | None = None,
    mse_scale_opt: bool | None = None,
    vae_offload: bool | None = None,
    vae_tiling: bool | None = None,
    vae_slicing: bool | None = None,
    allow_tf32: bool | None = None,
    max_vram_gb: float | None = None,
    max_ram_gb: float | None = None,
    cache_dir: str | Path = DEFAULT_SLAB_CACHE_DIR,
    use_slab_cache: bool = True,
    sequential_offload: bool = False,
) -> dict[str, Any]:
    """Generate photorealistic images or masked edits via Z-Image-Turbo + NexusSimple acceleration."""
    if has_inprocess_diffusers_cuda():
        return run_z_image_inprocess(
            prompt,
            model_dir=model_dir,
            output_path=output_path,
            width=width,
            height=height,
            steps=steps,
            guidance_scale=guidance_scale,
            seed=seed,
            base_image=base_image,
            references=references,
            ref_blend=ref_blend,
            mask_image=mask_image,
            bbox=bbox,
            mask_shape=mask_shape,
            feather_ratio=feather_ratio,
            preserve_context=preserve_context,
            detail_enhance=detail_enhance,
            grade=grade,
            optics=optics,
            strength=strength,
            profile=profile,
            quant_bits=quant_bits,
            quant_mode=quant_mode,
            group_size=group_size,
            io_chunk_bytes=io_chunk_bytes,
            min_numel=min_numel,
            mse_scale_opt=mse_scale_opt,
            vae_offload=vae_offload,
            vae_tiling=vae_tiling,
            vae_slicing=vae_slicing,
            allow_tf32=allow_tf32,
            max_vram_gb=max_vram_gb,
            max_ram_gb=max_ram_gb,
            cache_dir=cache_dir,
            use_slab_cache=use_slab_cache,
            sequential_offload=sequential_offload,
        )

    cuda_py = find_cuda_python()
    if cuda_py is None:
        raise RuntimeError(
            "CUDA diffusers environment not found. Set NEXUS_IMAGE_CUDA_PYTHON or install torch+diffusers with CUDA."
        )

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        base_arg = None
        if base_image is not None:
            if isinstance(base_image, (str, Path)):
                base_arg = str(base_image)
            else:
                bp = td_p / "base_in.png"
                _ensure_rgb_pil(base_image).save(str(bp))
                base_arg = str(bp)
        mask_arg = None
        if mask_image is not None:
            if isinstance(mask_image, (str, Path)):
                mask_arg = str(mask_image)
            else:
                mp = td_p / "mask_in.png"
                _PILImage.fromarray(
                    _np.clip(_np.asarray(mask_image, dtype=_np.float32) * 255.0, 0, 255).astype(_np.uint8),
                    mode="L",
                ).save(str(mp))
                mask_arg = str(mp)

        payload = {
            "prompt": prompt,
            "model_dir": str(model_dir),
            "output_path": str(output_path),
            "width": int(width),
            "height": int(height),
            "steps": int(steps),
            "guidance_scale": float(guidance_scale),
            "seed": int(seed),
            "base_image": base_arg,
            "references": [str(r) for r in references] if isinstance(references, (list, tuple)) else (str(references) if isinstance(references, (str, Path)) else None),
            "ref_blend": float(ref_blend),
            "mask_image": mask_arg,
            "bbox": list(bbox) if bbox is not None else None,
            "mask_shape": mask_shape,
            "feather_ratio": float(feather_ratio),
            "preserve_context": bool(preserve_context),
            "detail_enhance": float(detail_enhance),
            "grade": grade,
            "optics": bool(optics),
            "strength": float(strength),
            "profile": profile,
            "quant_bits": quant_bits,
            "quant_mode": quant_mode,
            "group_size": group_size,
            "io_chunk_bytes": io_chunk_bytes,
            "min_numel": min_numel,
            "mse_scale_opt": mse_scale_opt,
            "vae_offload": vae_offload,
            "vae_tiling": vae_tiling,
            "vae_slicing": vae_slicing,
            "allow_tf32": allow_tf32,
            "cache_dir": str(cache_dir),
            "use_slab_cache": bool(use_slab_cache),
            "sequential_offload": bool(sequential_offload),
        }
        req_p = td_p / "req.json"
        req_p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        cmd = [str(cuda_py), "-m", "nexus_image.z_image_backend", str(req_p)]
        env = dict(os.environ)
        env["PYTHONUTF8"] = "1"
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600)
        if proc.returncode != 0:
            raise RuntimeError(
                f"CUDA worker failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        for ln in reversed(lines):
            if ln.startswith("{") and ln.endswith("}"):
                return json.loads(ln)
        raise RuntimeError(f"Unexpected CUDA worker output: {proc.stdout}")


if __name__ == "__main__":
    if len(sys.argv) >= 2:
        cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
        out = run_z_image_inprocess(**cfg)
        print(json.dumps(out, ensure_ascii=False))
