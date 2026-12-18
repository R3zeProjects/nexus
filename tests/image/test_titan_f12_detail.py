"""F12 aligned local detail: only the opt-in RGB replacement is evaluated here."""

import os

import numpy as np
from PIL import Image
import pytest

from nexus_image import edit_image_region
from nexus_image import continuity


@pytest.fixture
def aligned(tmp_path):
    base = np.full((19, 37, 3), [0, 1, 0], np.uint8)
    patch = np.full_like(base, [1, 0, 1])
    patch[5:12, 3:11] = [240, 120, 60]
    mask = np.zeros(base.shape[:2], np.uint8)
    mask[5:12, 3:11] = 255
    mask[12, 11] = 128
    return base, patch, mask, tmp_path / "replacement.png"


def test_replacement_is_local_and_no_inference(aligned, monkeypatch):
    base, patch, mask, out = aligned

    def unexpected(*_args, **_kwargs):
        pytest.fail("procedural or neural path used for explicit RGB replacement")

    monkeypatch.setattr(continuity, "estimate_pseudo_depth_and_regions", unexpected)
    monkeypatch.setattr(continuity, "render_frame_pro", unexpected)
    monkeypatch.setattr(continuity, "MicroExpertRegistry", unexpected)
    res = edit_image_region(base, replacement=patch, mask=mask, output_path=out)
    with Image.open(out) as image:
        rgb = np.asarray(image.convert("RGB"))
    assert res["edited_pixels"] == res["changed_pixels"] == 57
    assert res["locked_pixels"] == 646 and res["micro_experts"] == []
    np.testing.assert_array_equal(rgb[mask == 0], base[mask == 0])
    np.testing.assert_array_equal(rgb[mask == 255], patch[mask == 255])
    assert tuple(rgb[12, 11]) == (1, 0, 1)


@pytest.mark.parametrize("mask_kind", ["uint8", "png", "pillow"])
def test_byte_mask_one_is_not_opaque(aligned, mask_kind):
    base, patch, mask, out = aligned
    base[:] = 0
    patch[:] = 255
    mask[:] = 0
    mask[9, 15] = 1
    if mask_kind == "png":
        mask_path = out.with_name("one.png")
        Image.fromarray(mask).save(mask_path)
        mask = mask_path
    elif mask_kind == "pillow":
        mask = Image.fromarray(mask)
    res = edit_image_region(base, replacement=patch, mask=mask)
    assert round(float(res["rgb"][9, 15, 0]) * 255) == 1
    assert res["edited_pixels"] == res["changed_pixels"] == 1


def test_dark_byte_inputs_and_boolean_support(aligned):
    base, patch, mask, _ = aligned
    patch[:] = 1
    res = edit_image_region(base, replacement=patch, mask=mask.astype(bool))
    np.testing.assert_array_equal(res["rgb"][mask == 0] * 255, base[mask == 0])
    np.testing.assert_array_equal(res["rgb"][mask > 0] * 255, patch[mask > 0])


def test_normalized_box_keeps_outside_and_does_not_modify_inputs(aligned):
    base, patch, _mask, _path = aligned
    before, after = base.copy(), patch.copy()
    res = edit_image_region(base, replacement=patch, bbox=(0.1, 0.2, 0.6, 0.7))
    outside = np.ones(base.shape[:2], dtype=bool)
    outside[4:13, 4:22] = False
    assert res["changed_pixels"] > 0 and res["edited_pixels"] == 9 * 18
    np.testing.assert_array_equal(res["rgb"][outside] * 255, base[outside])
    np.testing.assert_array_equal(base, before)
    np.testing.assert_array_equal(patch, after)


@pytest.mark.parametrize("invalid", [
    "empty", "wrong_mask", "wrong_image", "same_rgb", "below_png_precision",
    "both", "neither", "generated", "nan", "out_of_range", "mask_range",
])
def test_bad_replacement_does_not_touch_destination(aligned, invalid):
    base, patch, mask, out = aligned
    kw = {"mask": mask}
    if invalid == "empty":
        kw["mask"] = np.zeros_like(mask)
    elif invalid == "wrong_mask":
        kw["mask"] = mask[:-1]
    elif invalid == "wrong_image":
        patch = patch[:-1]
    elif invalid == "same_rgb":
        patch = base
    elif invalid == "below_png_precision":
        kw["mask"] = np.ones_like(mask)
        patch = base + 1
    elif invalid == "both":
        kw["bbox"] = (0, 0, 1, 1)
    elif invalid == "neither":
        kw = {}
    elif invalid == "generated":
        kw["prompt"] = "draw anew"
    elif invalid == "nan":
        patch = patch.astype(np.float32) / 255
        patch[0, 0, 1] = np.nan
    elif invalid == "out_of_range":
        patch = patch.astype(np.int16)
        patch[0, 0, 0] = 256
    elif invalid == "mask_range":
        kw["mask"] = mask.astype(np.float32)
    out.write_bytes(b"keep")
    with pytest.raises(ValueError):
        edit_image_region(base, replacement=patch, output_path=out, overwrite=True, **kw)
    assert out.read_bytes() == b"keep"
    assert not list(out.parent.glob(".nexus-detail-*"))


def test_api_accepts_paths_but_never_overwrites_an_input(aligned):
    base, patch, mask, out = aligned
    paths = [out.with_name(name) for name in ("before.png", "after.png", "mask.png")]
    for arr, path in zip((base, patch, mask), paths):
        Image.fromarray(arr).save(path)
    original_bytes = [p.read_bytes() for p in paths]
    os.link(paths[0], out)
    for target in (*paths, out):
        with pytest.raises(ValueError, match="input"):
            edit_image_region(paths[0], replacement=paths[1], mask=paths[2],
                              output_path=target, overwrite=True)
    assert [p.read_bytes() for p in paths] == original_bytes
    assert out.read_bytes() == original_bytes[0]
