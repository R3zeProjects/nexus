"""T-F12-SEED only changes the explicit NumPy route, not the legacy expert policy."""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest

from nexus_image import continuity, edit_image_region, micro_experts


@pytest.fixture
def scene():
    rgb = np.arange(19 * 37 * 3, dtype=np.uint16).reshape((19, 37, 3))
    rgb = (rgb % 253).astype(np.uint8)
    mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
    mask[3:16, 5:32] = 255
    mask[6:9, 8:16] = 0
    mask[12:16, 20:24] = 127
    return rgb, mask


_CHILD = r"""
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
from nexus_image import edit_image_region
p = Path(sys.argv[1])
s = int(sys.argv[2])
rgb = (np.arange(19 * 37 * 3, dtype=np.uint16).reshape((19, 37, 3)) % 253).astype(np.uint8)
mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
mask[3:16, 5:32] = 255
mask[6:9, 8:16] = 0
mask[12:16, 20:24] = 127
r = edit_image_region(rgb, mask=mask, cpu_expert_seed=s, output_path=p)
print(json.dumps({"png": sha256(p.read_bytes()).hexdigest(), "salt": hash("nexus-salt-probe-v1"),
                  "changed": r["changed_pixels"], "backend": r["micro_experts"][0]["backend"]}))
"""


def test_process_to_process_png_and_new_seed(scene, tmp_path):
    base, mask = scene
    opts = [sys.executable, "-s", "-B", "-c", _CHILD]
    work = Path(__file__).resolve().parents[1]
    paths = [tmp_path / f"result-{i}.png" for i in range(4)]
    results = []
    for path, salt, seed in zip(paths, ("0", "193", "4294967295", "193"), (0, 0, 0, 43)):
        r = subprocess.run(
            [*opts, str(path), str(seed)], cwd=work, check=True, timeout=30, capture_output=True, text=True,
            env={**os.environ, "PYTHONHASHSEED": salt, "PYTHONPATH": "",
                 "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        )
        results.append(json.loads(r.stdout))
    assert len({r["salt"] for r in results[:3]}) == 3
    assert len({r["png"] for r in results[:3]}) == 1
    assert results[1]["salt"] == results[3]["salt"] and results[1]["png"] != results[3]["png"]
    for path, result in zip(paths, results):
        assert result["backend"] == "numpy" and result["changed"] > 0
        with Image.open(path) as image:
            out = np.asarray(image.convert("RGB"))
        np.testing.assert_array_equal(out[mask == 0], base[mask == 0])
        assert sha256(path.read_bytes()).hexdigest() == result["png"]


def test_explicit_cpu_never_constructs_torch_or_looks_up_a_registry(scene, monkeypatch):
    base, mask = scene

    def unexpected(*_a, **_kw):
        pytest.fail("seeded CPU edit invoked Torch, registry or the renderer")

    monkeypatch.setattr(micro_experts, "_torch", object())
    monkeypatch.setattr(micro_experts, "_MicroRegionConvNet", unexpected, raising=False)
    monkeypatch.setattr(continuity, "MicroExpertRegistry", unexpected)
    monkeypatch.setattr(continuity, "render_frame_pro", unexpected)
    r = edit_image_region(base, mask=mask, cpu_expert_seed=43, region="water")
    assert r["micro_experts"] == [{"region": "water", "source": "builtin_seeded_v1", "backend": "numpy"}]
    assert r["cpu_expert_seed"] == 43 and r["changed_pixels"] > 0


@pytest.mark.parametrize("seed", [False, True, -1, 2**64, 1.5, "1"])
def test_invalid_cpu_seed_leaves_destination_untouched(scene, seed, tmp_path):
    base, mask = scene
    out = tmp_path / "untouched.png"
    out.write_bytes(b"old")
    with pytest.raises(ValueError, match="cpu_expert_seed"):
        edit_image_region(base, mask=mask, cpu_expert_seed=seed, output_path=out, overwrite=True)
    assert out.read_bytes() == b"old"


def test_seed_range_allows_both_boundaries_and_selects_region(scene):
    base, mask = scene
    a = edit_image_region(base, mask=mask, cpu_expert_seed=0)
    b = edit_image_region(base, mask=mask, cpu_expert_seed=np.uint64(2**64 - 1))
    w = edit_image_region(base, mask=mask, cpu_expert_seed=0, region="water")
    assert a["cpu_expert_seed"] == 0 and b["cpu_expert_seed"] == 2**64 - 1
    assert not np.array_equal(a["rgb"], b["rgb"])
    assert not np.array_equal(a["rgb"], w["rgb"])


@pytest.mark.parametrize("blocked", [
    "none", "both", "empty", "no-op", "prompt", "replacement", "memory", "expert",
    "external seed", "wrong region",
])
def test_cpu_route_rejects_mixed_or_empty_inputs(scene, tmp_path, blocked):
    base, mask = scene
    kw = {"mask": mask}
    if blocked == "none":
        kw = {}
    elif blocked == "both":
        kw["bbox"] = (0, 0, 1, 1)
    elif blocked == "empty":
        kw["mask"] = np.zeros_like(mask)
    elif blocked == "no-op":
        kw["mask"] = np.ones_like(mask)
    elif blocked == "prompt":
        kw["prompt"] = "make a different scene"
    elif blocked == "replacement":
        kw["replacement"] = base
    elif blocked == "memory":
        kw["memory"] = object()
    elif blocked == "expert":
        kw["expert_registry"] = object()
    elif blocked == "external seed":
        kw["seed"] = 27
    elif blocked == "wrong region":
        kw["region"] = "custom"
    out = tmp_path / "refused.png"
    with pytest.raises(ValueError):
        edit_image_region(base, cpu_expert_seed=0, output_path=out, **kw)
    assert not out.exists()


def test_cpu_bbox_and_alias_guard(scene, tmp_path):
    base, _ = scene
    source = tmp_path / "base.png"
    Image.fromarray(base).save(source)
    before = source.read_bytes()
    alias = tmp_path / "alias.png"
    os.link(source, alias)
    with pytest.raises(ValueError, match="input"):
        edit_image_region(source, cpu_expert_seed=0, bbox=(0.1, 0.2, 0.6, 0.7),
                          output_path=alias, overwrite=True)
    result = edit_image_region(source, cpu_expert_seed=0, bbox=(0.1, 0.2, 0.6, 0.7))
    outside = np.ones(base.shape[:2], dtype=bool)
    outside[4:13, 4:22] = False
    assert result["edited_pixels"] == 162
    np.testing.assert_array_equal(result["rgb"][outside] * 255, base[outside])
    assert source.read_bytes() == alias.read_bytes() == before
