"""Unit tests for multi-reference composition and harmonization in SDXL / Pony Diffusion backend."""
from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from nexus_image.reference_bank import analyze_references
from nexus_image.sdxl_backend import (
    collect_sdxl_references,
    compose_multi_reference_init,
    generate_sdxl,
)


def _make_solid_png(path: Path, rgb: tuple[int, int, int], size: tuple[int, int] = (256, 256)) -> Path:
    im = Image.new("RGB", size, rgb)
    im.save(str(path))
    return path


def test_collect_sdxl_references_dedup_order_and_folder(tmp_path: Path) -> None:
    r1 = _make_solid_png(tmp_path / "a.png", (220, 40, 40))
    r2 = _make_solid_png(tmp_path / "b.png", (40, 220, 40))
    folder = tmp_path / "refs_dir"
    folder.mkdir()
    r3 = _make_solid_png(folder / "c.png", (40, 40, 220))
    r4 = _make_solid_png(folder / "d.jpg", (220, 220, 40))

    base, all_refs = collect_sdxl_references(
        r1,
        [str(r1), str(r2), str(folder), str(tmp_path / "missing.png")],
    )
    assert base == r1.resolve()
    assert all_refs == [r1.resolve(), r2.resolve(), r3.resolve(), r4.resolve()]


def test_compose_multi_reference_init_uses_every_reference(tmp_path: Path) -> None:
    colors = [
        (240, 30, 30),    # red
        (30, 240, 30),    # green
        (30, 30, 240),    # blue
        (240, 230, 30),   # yellow
        (30, 230, 240),   # cyan
        (240, 30, 230),   # magenta
    ]
    paths = [_make_solid_png(tmp_path / f"ref_{i}.png", c, size=(320, 240)) for i, c in enumerate(colors)]

    # 1 ref -> single_img2img
    im1, mode1, str1 = compose_multi_reference_init(None, paths[:1], 512, 512)
    assert (im1.size, mode1, str1) == ((512, 512), "single_img2img", 0.62)

    # N = 2, 3, 4, 6 -> multi_ref_fusion with full coverage and non-zero influence from every ref
    for n in (2, 3, 4, 6):
        subset = paths[:n]
        stats = analyze_references(subset)
        im_n, mode_n, str_n = compose_multi_reference_init(None, subset, 512, 512, ref_stats=stats)
        assert im_n.size == (512, 512)
        assert im_n.mode == "RGB"
        assert mode_n == "multi_ref_fusion"
        assert str_n == (0.74 if n == 2 else 0.78)
        arr = np.asarray(im_n, dtype=np.float32)
        assert float(arr.min()) >= 0.0 and float(arr.mean()) > 20.0

    # Strictly verify that omitting ANY of 4 corner references measurably alters that corner's dominant RGB
    full_im, _, _ = compose_multi_reference_init(None, paths[:4], 512, 512)
    full_arr = np.asarray(full_im, dtype=np.float32)
    corners = [
        full_arr[20:100, 20:100].mean(axis=(0, 1)),      # top-left -> red (0)
        full_arr[20:100, 412:492].mean(axis=(0, 1)),    # top-right -> green (1)
        full_arr[412:492, 20:100].mean(axis=(0, 1)),    # bottom-left -> blue (2)
        full_arr[412:492, 412:492].mean(axis=(0, 1)),   # bottom-right -> yellow (3)
    ]
    assert corners[0][0] > corners[0][1] + 80.0 and corners[0][0] > corners[0][2] + 80.0
    assert corners[1][1] > corners[1][0] + 80.0 and corners[1][1] > corners[1][2] + 80.0
    assert corners[2][2] > corners[2][0] + 80.0 and corners[2][2] > corners[2][1] + 80.0
    assert corners[3][0] > corners[3][2] + 80.0 and corners[3][1] > corners[3][2] + 80.0

    # base_ref + 3 style refs -> base_plus_style_refs shifts base colors toward extra refs
    neutral_base = _make_solid_png(tmp_path / "base_gray.png", (128, 128, 128), size=(512, 512))
    warm_refs = [_make_solid_png(tmp_path / f"warm_{i}.png", (245, 90, 25)) for i in range(3)]
    im_bp, mode_bp, str_bp = compose_multi_reference_init(neutral_base, [neutral_base] + warm_refs, 512, 512)
    assert (im_bp.size, mode_bp, str_bp) == ((512, 512), "base_plus_style_refs", 0.64)
    bp_mean = np.asarray(im_bp, dtype=np.float32).mean(axis=(0, 1))
    assert bp_mean[0] > bp_mean[2] + 20.0


def test_generate_sdxl_multi_reference_pipeline_integration(tmp_path: Path, monkeypatch) -> None:
    ckpt = tmp_path / "ponyDiffusionV6XL.safetensors"
    ckpt.write_bytes(b"stub")
    refs = [
        _make_solid_png(tmp_path / "r1.png", (220, 40, 40)),
        _make_solid_png(tmp_path / "r2.png", (40, 220, 40)),
        _make_solid_png(tmp_path / "r3.png", (40, 40, 220)),
    ]

    recorded: list[dict] = []

    class _FakeImg2Img:
        def __call__(self, **kw):
            recorded.append(kw)
            out_im = kw["image"].copy()
            return SimpleNamespace(images=[out_im])

    class _FakePipe:
        vae = SimpleNamespace(enable_tiling=lambda: None)

    class _FakeImg2ImgFactory:
        @staticmethod
        def from_pipe(pipe):
            return _FakeImg2Img()

    fake_diffusers = ModuleType("diffusers")
    fake_diffusers.StableDiffusionXLImg2ImgPipeline = _FakeImg2ImgFactory  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)
    monkeypatch.setattr("nexus_image.sdxl_backend._get_or_load_pipeline", lambda *a, **k: _FakePipe())

    with patch("torch.cuda.is_available", return_value=False):
        # 1) 3 refs -> multi_ref_fusion, strength=0.78
        res3 = generate_sdxl(ckpt, "lighthouse on sea cliff", tmp_path / "out3.png", refs=[str(r) for r in refs])
        assert res3["references_used"] == 3
        assert res3["reference_mode"] == "multi_ref_fusion"
        assert Path(res3["output"]).is_file()
        assert len(recorded) == 1
        assert recorded[0]["strength"] == 0.78
        assert "score_9" in recorded[0]["prompt"]
        assert "matching reference aesthetic" in recorded[0]["prompt"]

        # 2) 1 ref -> single_img2img, strength=0.62
        res1 = generate_sdxl(ckpt, "lighthouse", tmp_path / "out1.png", refs=[str(refs[0])])
        assert res1["references_used"] == 1
        assert res1["reference_mode"] == "single_img2img"
        assert recorded[1]["strength"] == 0.62

        # 3) base_ref + 2 extra refs -> base_plus_style_refs, strength=0.64
        res_bp = generate_sdxl(
            ckpt,
            "lighthouse",
            tmp_path / "out_bp.png",
            base_ref=str(refs[0]),
            refs=[str(refs[1]), str(refs[2])],
        )
        assert res_bp["references_used"] == 3
        assert res_bp["reference_mode"] == "base_plus_style_refs"
        assert recorded[2]["strength"] == 0.64
