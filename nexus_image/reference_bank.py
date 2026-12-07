"""Multi-reference & reference-folder detail extractor and harmonizer for NexusImage.

Accepts a single base reference image plus an array of reference images or a folder path,
extracting color palettes, lighting/contrast statistics, texture descriptors, and any
NexusMemory scene contexts so generated frames & localized edits inherit reference details.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"})


def resolve_reference_paths(refs: str | Path | Sequence[str | Path | Any] | None) -> list[Any]:
    """Expand a single image, list/tuple of images, or directory path into a flat list of image sources."""
    if refs is None:
        return []
    if isinstance(refs, (str, Path)):
        p = Path(refs)
        if p.is_dir():
            return sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in _IMAGE_EXTS)
        if p.is_file():
            return [p]
        raise FileNotFoundError(f"Reference path not found: {p}")
    if isinstance(refs, (Image.Image, np.ndarray)):
        return [refs]
    out: list[Any] = []
    for item in refs:
        if isinstance(item, (str, Path)):
            p = Path(item)
            if p.is_dir():
                out.extend(sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in _IMAGE_EXTS))
            elif p.is_file():
                out.append(p)
            else:
                raise FileNotFoundError(f"Reference file not found: {p}")
        elif item is not None:
            out.append(item)
    return out


def _load_rgb_float(src: Any, max_side: int = 256) -> np.ndarray:
    if isinstance(src, Image.Image):
        im = src.convert("RGB")
    elif isinstance(src, (str, Path)):
        with Image.open(str(src)) as opened:
            im = opened.convert("RGB")
    else:
        arr = np.asarray(src, dtype=np.float32)
        if float(arr.max()) > 1.5:
            arr = arr / 255.0
        im = Image.fromarray((arr[..., :3] * 255.0).clip(0, 255).astype(np.uint8), mode="RGB")
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
    return np.asarray(im, dtype=np.float32) / 255.0


def _describe_color_tone(mean_rgb: np.ndarray, sat: float, luma: float) -> str:
    r, g, b = float(mean_rgb[0]), float(mean_rgb[1]), float(mean_rgb[2])
    tone_parts: list[str] = []
    if luma < 0.28:
        tone_parts.append("deep moody low-key lighting")
    elif luma > 0.72:
        tone_parts.append("bright airy high-key lighting")
    else:
        tone_parts.append("balanced natural lighting")
    if sat < 0.14:
        tone_parts.append("muted neutral palette")
    else:
        if r > g + 0.08 and r > b + 0.08:
            tone_parts.append("warm golden-crimson tones")
        elif g > r + 0.05 and g > b + 0.05:
            tone_parts.append("rich emerald-green tones")
        elif b > r + 0.06 and b > g + 0.04:
            tone_parts.append("cool sapphire-blue tones")
        elif r > b + 0.08 and g > b + 0.06:
            tone_parts.append("warm amber-gold tones")
        else:
            tone_parts.append("rich vibrant color palette")
    return ", ".join(tone_parts)


def analyze_references(
    refs: str | Path | Sequence[str | Path | Any] | None,
    *,
    prompt_cache: Any | None = None,
    max_refs: int = 8,
) -> dict[str, Any]:
    """Analyze an array or folder of reference images and synthesize detail/lighting guidance."""
    sources = resolve_reference_paths(refs)[: max(1, int(max_refs))]
    if not sources:
        return {
            "count": 0,
            "mean_rgb": None,
            "std_rgb": None,
            "prompt_suffix": "",
            "recalled_contexts": [],
            "sources": [],
        }

    means: list[np.ndarray] = []
    stds: list[np.ndarray] = []
    sats: list[float] = []
    edges: list[float] = []
    recalled: list[str] = []
    src_labels: list[str] = []

    for src in sources:
        arr = _load_rgb_float(src)
        means.append(arr.mean(axis=(0, 1)))
        stds.append(arr.std(axis=(0, 1)))
        cmax = arr.max(axis=-1)
        cmin = arr.min(axis=-1)
        sats.append(float(np.mean((cmax - cmin) / np.maximum(cmax, 1e-4))))
        gx = np.abs(np.diff(arr, axis=1)).mean()
        gy = np.abs(np.diff(arr, axis=0)).mean()
        edges.append(float(0.5 * (gx + gy)))
        if isinstance(src, (str, Path)):
            src_labels.append(str(src))
            if prompt_cache is not None and hasattr(prompt_cache, "get_scene_context"):
                ctx = prompt_cache.get_scene_context(src)
                if ctx:
                    recalled.append(ctx)
        else:
            src_labels.append("<in-memory>")

    mean_rgb = np.mean(means, axis=0)
    std_rgb = np.mean(stds, axis=0)
    mean_sat = float(np.mean(sats))
    mean_luma = float(0.299 * mean_rgb[0] + 0.587 * mean_rgb[1] + 0.114 * mean_rgb[2])
    mean_edge = float(np.mean(edges))

    tone_desc = _describe_color_tone(mean_rgb, mean_sat, mean_luma)
    detail_desc = "fine intricate surface texture" if mean_edge > 0.055 else "smooth soft tonal gradients"
    suffix_parts = [f"matching reference aesthetic ({tone_desc}, {detail_desc})"]
    if recalled:
        suffix_parts.append(f"incorporating reference details: {recalled[0][:140]}")

    return {
        "count": len(sources),
        "mean_rgb": [round(float(v), 4) for v in mean_rgb],
        "std_rgb": [round(float(v), 4) for v in std_rgb],
        "saturation": round(mean_sat, 4),
        "luminance": round(mean_luma, 4),
        "detail_score": round(mean_edge, 4),
        "prompt_suffix": ", ".join(suffix_parts),
        "recalled_contexts": recalled,
        "sources": src_labels,
    }


def harmonize_image_with_references(
    image: Image.Image,
    ref_stats: dict[str, Any],
    *,
    mask_arr: np.ndarray | None = None,
    blend: float = 0.25,
) -> Image.Image:
    """Subtly align local color/contrast moments toward reference statistics (only inside mask if given)."""
    if not ref_stats or not ref_stats.get("count") or ref_stats.get("mean_rgb") is None or blend <= 0.0:
        return image
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    ref_mean = np.asarray(ref_stats["mean_rgb"], dtype=np.float32).reshape(1, 1, 3)
    ref_std = np.maximum(np.asarray(ref_stats["std_rgb"], dtype=np.float32).reshape(1, 1, 3), 0.04)

    if mask_arr is not None:
        m = np.asarray(mask_arr, dtype=np.float32)
        active = m > 0.1
        if not np.any(active):
            return image
        cur_mean = arr[active].mean(axis=0).reshape(1, 1, 3)
        cur_std = np.maximum(arr[active].std(axis=0).reshape(1, 1, 3), 0.04)
        shifted = np.clip((arr - cur_mean) * (ref_std / cur_std) + ref_mean, 0.0, 1.0)
        eff = (m * float(blend))[..., None]
        out = np.clip(arr * (1.0 - eff) + shifted * eff, 0.0, 1.0)
        out[~active] = arr[~active]
    else:
        cur_mean = arr.mean(axis=(0, 1), keepdims=True)
        cur_std = np.maximum(arr.std(axis=(0, 1), keepdims=True), 0.04)
        shifted = np.clip((arr - cur_mean) * (ref_std / cur_std) + ref_mean, 0.0, 1.0)
        out = np.clip(arr * (1.0 - float(blend)) + shifted * float(blend), 0.0, 1.0)
    return Image.fromarray((out * 255.0 + 0.5).clip(0, 255).astype(np.uint8), mode="RGB")


class PagedReferenceIndex:
    """ACSOE 0.2.0-backed O(page_rows) disk-paged visual reference index for large reference folders."""

    def __init__(self, index_dir: str | Path) -> None:
        from nexus_simple import DiskPagedKVStore

        self.store = DiskPagedKVStore(index_dir, key_dim=16, value_dim=8)
        self.paths_file = Path(index_dir) / "ref_paths.txt"

    @staticmethod
    def _embed_image_16d(src: Any) -> tuple[np.ndarray, np.ndarray]:
        arr = _load_rgb_float(src, max_side=128)
        mean_rgb = arr.mean(axis=(0, 1))
        std_rgb = arr.std(axis=(0, 1))
        h_half = arr.shape[0] // 2
        top_rgb = arr[:h_half].mean(axis=(0, 1))
        bot_rgb = arr[h_half:].mean(axis=(0, 1))
        gx = float(np.abs(np.diff(arr, axis=1)).mean())
        gy = float(np.abs(np.diff(arr, axis=0)).mean())
        luma = float(0.299 * mean_rgb[0] + 0.587 * mean_rgb[1] + 0.114 * mean_rgb[2])
        sat = float(np.mean((arr.max(axis=-1) - arr.min(axis=-1)) / np.maximum(arr.max(axis=-1), 1e-4)))
        key = np.concatenate([mean_rgb, std_rgb, top_rgb, bot_rgb, [gx, gy, luma, sat]]).astype(np.float32)
        val = np.concatenate([mean_rgb, std_rgb, [luma, sat]]).astype(np.float32)
        return key, val

    def index_folder(self, folder_or_refs: str | Path | Sequence[str | Path | Any]) -> int:
        sources = resolve_reference_paths(folder_or_refs)
        if not sources:
            return 0
        keys, vals, labels = [], [], []
        for s in sources:
            k, v = self._embed_image_16d(s)
            keys.append(k)
            vals.append(v)
            labels.append(str(s))
        self.store.append(np.stack(keys, axis=0), np.stack(vals, axis=0))
        with self.paths_file.open("a", encoding="utf-8") as f:
            for lbl in labels:
                f.write(lbl + "\n")
        return len(sources)

    def query_aesthetic(self, query_image: Any, *, page_rows: int = 32) -> dict[str, Any]:
        """Compute O(page_rows) online-softmax weighted aesthetic vector from all indexed references on disk."""
        from nexus_simple import paged_attention_np

        q_key, _ = self._embed_image_16d(query_image)
        blended = paged_attention_np(self.store, q_key, page_rows=page_rows)
        return {
            "rows_indexed": self.store.rows,
            "mean_rgb": [round(float(v), 4) for v in blended[:3]],
            "std_rgb": [round(float(v), 4) for v in blended[3:6]],
            "luminance": round(float(blended[6]), 4),
            "saturation": round(float(blended[7]), 4),
            "digest": self.store.checkpoint_digest(),
        }
