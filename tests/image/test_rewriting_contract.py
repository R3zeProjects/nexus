import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from nexus_image import ImageRewriteRequest, ImageRewritingPipeline, attach_nexus_image
from nexus_image import z_image_backend as z
from nexus_image.regions import box_alpha, composite, mask_plane, smooth
from nexus_simple import NexusMemory
from PIL import Image


class Writer:
    closed = False
    busy = peak = 0

    async def rewrite(self, description, style):
        self.busy += 1
        self.peak = max(self.peak, self.busy)
        await asyncio.sleep(0)
        self.busy -= 1
        return "bright " + description

    def close(self):
        self.closed = True


def test_bounded_ordered_pipeline():
    w = Writer()
    reqs = [
        ImageRewriteRequest(str(i), tags=["Night", "night"], target_style="watercolor")
        for i in range(5)
    ]
    with ImageRewritingPipeline(w, concurrency=2) as p:
        rs = asyncio.run(p.rewrite_batch_descriptions(reqs))
        assert w.peak == 2
        assert [x.rewritten_description for x in rs] == [
            f"bright {i}" for i in range(5)
        ]
        assert rs[0].tags == ["Night", "bright"]
        assert rs[0].rewritten_prompt.count("watercolor") == 1
        assert rs[0].metadata["text_rewriting_quality"] is None
    assert not w.closed
    with pytest.raises(RuntimeError):
        asyncio.run(p.rewrite_image_description(reqs[0]))


def test_constraints_never_cut_silently():
    with pytest.raises(ValueError):
        ImageRewriteRequest("   ")
    with ImageRewritingPipeline(Writer(), prompt_chars=15) as p:
        req = ImageRewriteRequest("trees", tags=["no birds"])
        with pytest.raises(ValueError):
            asyncio.run(p.rewrite_image_description(req))
        with pytest.raises(ValueError):
            asyncio.run(p.render(req, None, "test.png", area=(0, 0, 1, 1)))
        with pytest.raises(ValueError):
            asyncio.run(p.render(req, None, "test.jpg"))


def test_mask_fidelity_and_no_wrap(tmp_path):
    raw = np.array([[0, 127, 255]], np.uint8)
    path = tmp_path / "mask.png"
    Image.fromarray(raw).save(path)
    for src in [raw, path, Image.fromarray(raw), (raw / 255).astype(np.float32)]:
        np.testing.assert_allclose(mask_plane(src, (3, 1)), raw / 255)
    x = np.zeros((8, 8))
    x[:, 0] = 1
    assert smooth(x)[:, -1].max() == 0
    for bad in [np.array([[-1]]), np.array([[np.inf]]), np.zeros((1, 1, 3))]:
        with pytest.raises(ValueError):
            mask_plane(bad)


@pytest.mark.parametrize("shape", ["ellipse", "rectangle"])
def test_roi_holes_and_exterior_are_exact(shape):
    a = box_alpha(31, 57, (5, 3, 51, 26), shape)
    a[6:15, 20:30] = 0
    x = np.random.default_rng(42).random((31, 57, 3), dtype=np.float32)
    y = composite(x, 1 - x, a)
    assert (x[a == 0] == y[a == 0]).all()
    assert (x[a > 0] != y[a > 0]).any()
    with pytest.raises(ValueError):
        box_alpha(8, 8, (1, 1, 0, 0))


def test_render_and_edit(tmp_path):
    async def render(p, renderer):
        a = await p.render(
            ImageRewriteRequest("sky"),
            renderer,
            tmp_path / "a.png",
            width=128,
            height=128,
        )
        b = await p.render(
            ImageRewriteRequest("cloud"),
            renderer,
            tmp_path / "b.png",
            base_image=a["image"]["image_path"],
            area=(0.25, 0.25, 0.75, 0.75),
            style="cyber_neon",
        )

        def read(item):
            with Image.open(item["image"]["image_path"]) as img:
                return np.asarray(img.convert("RGB"))

        change = np.any(read(a) != read(b), axis=2)
        assert np.any(change[32:96, 32:96])
        change[32:96, 32:96] = False
        assert not change.any()

    with (
        NexusMemory(embed_provider="hash_offline", use_bpcn=False) as mem,
        ImageRewritingPipeline(Writer()) as p,
    ):
        asyncio.run(render(p, attach_nexus_image(mem)))


def test_checkpoint_identity_and_release(tmp_path, monkeypatch):
    x, y = tmp_path / "a/model", tmp_path / "b/model"
    assert z._model_key(x) != z._model_key(y)
    old = z._model_key(x)
    (x / "transformer").mkdir(parents=True)
    (x / "transformer/config.json").write_text("{}")
    assert old != z._model_key(x)
    s = Mock()
    monkeypatch.setattr(z, "_SESSION_CACHE", {"slot": s})
    z.release_heavy_zimage_session()
    z.release_heavy_zimage_session()
    s.close.assert_called_once()


def test_worker_preserves_budget_and_grayscale(tmp_path, monkeypatch):
    monkeypatch.setattr(z, "has_inprocess_diffusers_cuda", lambda: False)
    monkeypatch.setattr(z, "find_cuda_python", lambda: Path("python"))

    def inspect(cmd, **kwargs):
        config = json.loads(Path(cmd[-1]).read_text())
        assert (config["max_vram_gb"], config["max_ram_gb"]) == (14, 28)
        with Image.open(config["mask_image"]) as img:
            assert img.getpixel((1, 0)) == 127
        return SimpleNamespace(returncode=0, stdout='{"ok":true}', stderr="")

    monkeypatch.setattr(z.subprocess, "run", inspect)
    result = z.generate_with_z_image_turbo(
        "sky",
        output_path=tmp_path / "a.png",
        mask_image=np.array([[0, 127, 255]], np.uint8),
        max_vram_gb=14,
        max_ram_gb=28,
    )
    assert result["ok"]
