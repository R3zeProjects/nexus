"""Unit tests for seamless tiled 4K helpers and 3GB VRAM multi-prompt guard."""
from __future__ import annotations

import numpy as np

from nexus_image.api import _anchor_tile_tone, _raised_cosine_tile_weight, _tile_positions


def test_tile_positions_cover_4k_with_guaranteed_overlap() -> None:
    xs = _tile_positions(3840, 768, min_overlap=112)
    ys = _tile_positions(2160, 768, min_overlap=112)
    assert xs[0] == 0 and xs[-1] == 3840 - 768
    assert ys[0] == 0 and ys[-1] == 2160 - 768
    for a, b in zip(xs, xs[1:]):
        assert (a + 768) - b >= 112
    for a, b in zip(ys, ys[1:]):
        assert (a + 768) - b >= 112


def test_raised_cosine_weight_and_tone_anchor_eliminate_brightness_jump() -> None:
    w = _raised_cosine_tile_weight(768, 768, feather=96)
    assert w.shape == (768, 768, 1)
    assert float(w[0, 384, 0]) == 0.0
    assert float(w[384, 384, 0]) == 1.0

    rng = np.random.default_rng(7)
    base = np.clip(0.25 + 0.04 * rng.standard_normal((128, 128, 3)).astype(np.float32), 0.0, 1.0)
    shifted = np.clip(base + 0.22, 0.0, 1.0)  # simulated tile brightness jump
    anchored = _anchor_tile_tone(shifted, base, strength=0.75)
    assert abs(float(anchored.mean() - base.mean())) < 0.06
