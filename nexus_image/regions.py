"""The same support, feathering and pixel lock for CPU/GPU paths."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image


def cosine(t):
    x = np.clip(np.asarray(t, dtype=np.float32), 0.0, 1.0)
    return (0.5 * (1.0 - np.cos(np.pi * x))).astype(np.float32)


def mask_plane(source, size=None, *, allow_resize=False):
    """Normalize grayscale float or byte masks without turning 127 into opaque white."""
    if isinstance(source, (str, Path)):
        with Image.open(source) as image:
            return mask_plane(image, size, allow_resize=allow_resize)
    if isinstance(source, Image.Image):
        source = source.convert("L")
    raw = np.asarray(source)
    if raw.ndim == 3 and raw.shape[-1] == 1:
        raw = raw[..., 0]
    if raw.ndim != 2 or not raw.size or not np.isfinite(raw).all():
        raise ValueError("expected a finite nonempty 2D grayscale mask")
    if raw.min() < 0 or raw.max() > 255:
        raise ValueError("mask values must be in [0,1] or [0,255]")
    plane = raw.astype(np.float32)
    if raw.max() > 1:
        plane /= 255.0
    if size and plane.shape != (size[1], size[0]):
        if not allow_resize:
            raise ValueError(f"mask shape {plane.shape} does not match image {size}")
        plane = np.asarray(
            Image.fromarray(plane).resize(size, Image.Resampling.NEAREST),
            dtype=np.float32,
        )
    return plane


def smooth(plane, passes=3):
    """Edge replication prevents the opposite edge from bleeding into a mask."""
    y = np.clip(np.asarray(plane, dtype=np.float32), 0, 1)
    for _ in range(passes):
        p = np.pad(y, 1, mode="edge")
        y = 0.4 * y + 0.15 * (p[1:-1, :-2] + p[1:-1, 2:] + p[:-2, 1:-1] + p[2:, 1:-1])
    return np.clip(y, 0, 1)


def box_alpha(h, w, box, shape="rectangle", feather=0.12):
    if len(box) != 4 or not all(math.isfinite(x) for x in box):
        raise ValueError("area must contain four finite values")
    if not 0 <= feather <= 0.5 or h < 1 or w < 1:
        raise ValueError("invalid image geometry or feather ratio")
    l, t, r, b = map(float, box)
    if max(map(abs, box)) <= 1:
        l, r, t, b = l * w, r * w, t * h, b * h
    if not (0 <= l < r <= w and 0 <= t < b <= h):
        raise ValueError("area must be inside the image with positive width and height")
    l, t, r, b = round(l), round(t), round(r), round(b)
    if l == r or t == b:
        raise ValueError("area is smaller than one pixel")
    # Broadcast only within the selection; no full-image x/y grids.
    x = np.arange(r - l, dtype=np.float32)[None, :] + 0.5
    y = np.arange(b - t, dtype=np.float32)[:, None] + 0.5
    if shape == "ellipse":
        d = 1 - np.sqrt((2 * x / (r - l) - 1) ** 2 + (2 * y / (b - t) - 1) ** 2)
    elif shape in ("rect", "rectangle", "box"):
        d = np.minimum(
            np.minimum(x, r - l - x) / (r - l), np.minimum(y, b - t - y) / (b - t)
        )
    else:
        raise ValueError("shape must be rectangle or ellipse")
    alpha = np.zeros((h, w), np.float32)
    alpha[t:b, l:r] = cosine(d / feather) if feather else (d > 0)
    return alpha


def composite(base, patch, alpha):
    """Copy the base once. Compute in the active rectangle and never write zero support."""
    if base.shape != patch.shape or alpha.shape != base.shape[:2]:
        raise ValueError("base, patch and mask dimensions must match")
    if not np.isfinite(alpha).all() or alpha.min() < 0 or alpha.max() > 1:
        raise ValueError("invalid alpha")
    out = base.copy()
    rows = np.flatnonzero(np.any(alpha, axis=1))
    cols = np.flatnonzero(np.any(alpha, axis=0))
    if rows.size and cols.size:
        roi = np.s_[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
        a = alpha[roi][..., None]
        blend = np.clip(base[roi] + (patch[roi] - base[roi]) * a, 0, 1)
        np.copyto(out[roi], blend, where=a > 0)
    return out
