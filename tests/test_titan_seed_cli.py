"""The offline, explicitly seeded CPU command is separate from edit and replace."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from nexus_simple import nexus_cli


def test_help_and_missing_extras(tmp_path):
    root = Path(__file__).resolve().parents[1]
    command = [sys.executable, "-S", "-m", "nexus_simple.nexus_cli", "edit-cpu"]
    opts = {
        "cwd": root, "env": {**os.environ, "PYTHONPATH": ""},
        "capture_output": True, "timeout": 15, "text": True, "encoding": "utf-8",
    }
    help_result = subprocess.run([*command, "--help"], check=False, **opts)
    assert help_result.returncode == 0
    assert "--seed" in help_result.stdout and "--mask" in help_result.stdout
    output = tmp_path / "out.png"
    r = subprocess.run([*command, "no-file.png", "--seed", "0", "--mask", "no-mask.png",
                        "-o", str(output)], check=False, **opts)
    assert r.returncode == 1 and not r.stdout and not output.exists()
    assert "python -m pip install" in r.stderr and "Pillow" in r.stderr
    assert "Traceback" not in r.stderr and " -e " not in r.stderr


@pytest.fixture
def fixture(tmp_path):
    np = pytest.importorskip("numpy")
    image = pytest.importorskip("PIL.Image")
    rgb = (np.arange(19 * 37 * 3, dtype=np.uint16).reshape((19, 37, 3)) % 253).astype(np.uint8)
    base, mask = [tmp_path / f"{n}.png" for n in ("original", "mask")]
    plane = np.zeros((19, 37), np.uint8)
    plane[3:16, 5:32] = 255
    plane[6:9, 8:16] = 0
    image.fromarray(rgb).save(base)
    image.fromarray(plane).save(mask)
    return ["edit-cpu", str(base), "--seed", "0", "--mask", str(mask)]


def test_mask_and_region_cli_json(fixture, tmp_path, capsys):
    import numpy as np
    from PIL import Image

    output = tmp_path / "папка" / "edited.png"
    assert nexus_cli.main([*fixture, "--expert", "water", "-o", str(output), "--json"]) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    data = json.loads(captured.out)
    assert data["image_path"] == str(output) and data["cpu_expert_seed"] == 0
    assert data["micro_experts"] == [{"region": "water", "source": "builtin_seeded_v1", "backend": "numpy"}]
    assert data["changed_pixels"] > 0 and data["locked_pixels"] > 0
    with Image.open(fixture[1]) as b, Image.open(fixture[5]) as m, Image.open(output) as o:
        zero = np.asarray(m) == 0
        np.testing.assert_array_equal(np.asarray(o.convert("RGB"))[zero], np.asarray(b)[zero])
    assert nexus_cli.main([*fixture[:4], "--region", "0.1,0.2,0.6,0.7",
                           "-o", str(output.with_name("region.png"))]) == 0
    assert "CPU seed=0" in capsys.readouterr().out


@pytest.mark.parametrize("removed", ["seed", "selection", "both", "bad type"])
def test_mode_requires_a_real_seed_and_one_selection(fixture, tmp_path, removed):
    args = fixture.copy()
    if removed == "seed":
        args = fixture[:2] + fixture[4:]
    elif removed == "selection":
        args = fixture[:4]
    elif removed == "both":
        args += ["--region", "0,0,1,1"]
    elif removed == "bad type":
        args[3] = "False"
    out = tmp_path / "no.png"
    with pytest.raises(SystemExit) as exc:
        nexus_cli.main([*args, "-o", str(out)])
    assert exc.value.code == 2 and not out.exists()


@pytest.mark.parametrize("seed", ["-1", str(2**64)])
def test_bad_seed_range_writes_nothing(fixture, seed, tmp_path, capsys):
    fixture[3] = seed
    out = tmp_path / "no.png"
    assert nexus_cli.main([*fixture, "-o", str(out)]) == 1
    assert "cpu_expert_seed" in capsys.readouterr().err and not out.exists()


def test_refuse_input_alias_or_unapproved_overwrite(fixture, tmp_path, capsys):
    source, mask = (Path(fixture[i]) for i in (1, 5))
    source_bytes, mask_bytes = source.read_bytes(), mask.read_bytes()
    out = tmp_path / "old.png"
    out.write_bytes(b"old")
    assert nexus_cli.main([*fixture, "-o", str(out)]) == 1
    assert "--overwrite" in capsys.readouterr().err and out.read_bytes() == b"old"
    hard = tmp_path / "hard.png"
    os.link(source, hard)
    symlink = tmp_path / "soft.png"
    symlink.symlink_to(source)
    for target in (source, mask, hard, symlink):
        assert nexus_cli.main([*fixture, "-o", str(target), "--overwrite"]) == 1
        assert "input" in capsys.readouterr().err
    assert source.read_bytes() == source_bytes and mask.read_bytes() == mask_bytes
    assert hard.samefile(source) and symlink.is_symlink()
    assert nexus_cli.main([*fixture, "-o", str(out), "--overwrite"]) == 0
    assert out.read_bytes().startswith(b"\x89PNG")
    assert not list(tmp_path.glob(".nexus-detail-*"))


def test_legacy_edit_still_calls_the_separate_api(fixture, tmp_path, capsys, monkeypatch):
    import nexus_image

    calls = []

    def legacy(image, prompt, **kwargs):
        calls.append((image, prompt, kwargs))
        kwargs["output"].write_bytes(b"legacy response")
        return {"profile": kwargs["profile"]}

    monkeypatch.setattr(nexus_image, "edit", legacy)
    out = tmp_path / "legacy.png"
    args = ["edit", fixture[1], "legacy prompt", "--seed", "17", "--region", "0,0,.5,.5",
            "--strength", ".25", "-o", str(out)]
    assert nexus_cli.main(args) == 0 and "profile=eco" in capsys.readouterr().out
    assert calls == [(fixture[1], "legacy prompt",
                      {"area": (0, 0, 0.5, 0.5), "strength": 0.25, "profile": "eco", "output": out, "seed": 17})]
