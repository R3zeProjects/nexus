"""The installed nexus command adds explicit CPU replacement, not model-based edit."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from nexus_simple import nexus_cli


def test_replace_help_and_dependency_message_without_extras(tmp_path):
    root = Path(__file__).resolve().parents[1]
    command = [sys.executable, "-S", "-m", "nexus_simple.nexus_cli", "replace"]
    options = {
        "cwd": root,
        "env": {**os.environ, "PYTHONPATH": "", "PYTHONIOENCODING": "utf-8"},
        "capture_output": True, "timeout": 15, "text": True, "encoding": "utf-8",
    }
    help_result = subprocess.run([*command, "--help"], check=False, **options)
    assert help_result.returncode == 0
    assert "--mask" in help_result.stdout and "--region" in help_result.stdout
    source = tmp_path / "input.png"
    source.touch()
    output = tmp_path / "out.png"
    error = subprocess.run([*command, str(source), str(source), "--mask", str(source),
                            "-o", str(output)], check=False, **options)
    assert error.returncode == 1
    assert "python -m pip install" in error.stderr and "Pillow" in error.stderr
    assert "Traceback" not in error.stderr and " -e " not in error.stderr
    assert not error.stdout and not output.exists()


@pytest.fixture
def originals(tmp_path):
    image = pytest.importorskip("PIL.Image")
    pytest.importorskip("numpy")
    base, patch, mask = [tmp_path / f"{name}.png" for name in ("before", "after", "mask")]
    image.new("RGB", (37, 19), (1, 2, 3)).save(base)
    image.new("RGB", (37, 19), (240, 120, 60)).save(patch)
    selection = image.new("L", (37, 19), 0)
    selection.paste(255, (3, 5, 11, 12))
    selection.save(mask)
    return ["replace", str(base), str(patch), "--mask", str(mask)]


def test_local_png_and_json(originals, tmp_path, capsys):
    from PIL import Image

    out = tmp_path / "папка" / "result.png"
    assert nexus_cli.main([*originals, "-o", str(out), "--json"]) == 0
    captured = capsys.readouterr()
    assert not captured.err
    data = json.loads(captured.out)
    assert data["image_path"] == str(out)
    assert data["changed_pixels"] == data["edited_pixels"] == 56
    assert data["locked_pixels"] == 37 * 19 - 56
    with Image.open(out) as image:
        rgb = image.convert("RGB")
        assert rgb.getpixel((0, 0)) == (1, 2, 3)
        assert rgb.getpixel((3, 5)) == (240, 120, 60)
        assert rgb.getpixel((11, 12)) == (1, 2, 3)


def test_one_normalized_region_or_mask(originals, tmp_path, capsys):
    args = [*originals[:3], "-o", str(tmp_path / "out.png")]
    for invalid in (
        [], ["--region", ".1,.2,9,.4"], ["--region", "nan,0,1,1"],
        [*originals[3:], "--region", "0,0,.5,.5"],
    ):
        with pytest.raises(SystemExit) as exc:
            nexus_cli.main([*args, *invalid])
        assert exc.value.code == 2
    assert nexus_cli.main([*args, "--region", ".1,.2,.6,.7"]) == 0
    assert "changed" in capsys.readouterr().out


def test_no_input_destinations_even_with_overwrite(originals, tmp_path, capsys):
    paths = [Path(originals[i]) for i in (1, 2, 4)]
    alias = tmp_path / "hardlink.png"
    os.link(paths[0], alias)
    symlink = tmp_path / "symlink.png"
    symlink.symlink_to(paths[0])
    dangling = tmp_path / "dangling.png"
    dangling.symlink_to(tmp_path / "absent.png")
    original_contents = [path.read_bytes() for path in paths]
    for path in (*paths, alias, symlink, dangling):
        assert nexus_cli.main([*originals, "-o", str(path), "--overwrite"]) == 1
        captured = capsys.readouterr()
        assert not captured.out and "input" in captured.err
    assert [path.read_bytes() for path in paths] == original_contents
    assert symlink.is_symlink() and dangling.is_symlink() and not dangling.exists()


def test_existing_output_consent_and_no_partial_png(originals, tmp_path, capsys, monkeypatch):
    from nexus_image import continuity

    out = tmp_path / "keep.png"
    args = [*originals, "-o", str(out)]
    out.write_bytes(b"old")
    assert nexus_cli.main(args) == 1
    assert "--overwrite" in capsys.readouterr().err
    assert out.read_bytes() == b"old"
    assert nexus_cli.main([*args, "--overwrite"]) == 0
    image = out.read_bytes()
    assert image.startswith(b"\x89PNG")
    files = set(tmp_path.iterdir())

    def partial_write(_rgb, path):
        Path(path).write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(continuity, "_save_rgb_png", partial_write)
    assert nexus_cli.main([*args, "--overwrite"]) == 1
    assert "disk full" in capsys.readouterr().err
    assert out.read_bytes() == image
    assert set(tmp_path.iterdir()) == files


def test_late_destination_is_not_overwritten(originals, tmp_path, capsys, monkeypatch):
    from nexus_image import continuity

    out = tmp_path / "late.png"
    actual_link = os.link

    def link_after_concurrent_write(source, target):
        assert target == out
        target.write_bytes(b"concurrent writer wins")
        return actual_link(source, target)

    monkeypatch.setattr(continuity.os, "link", link_after_concurrent_write)
    assert nexus_cli.main([*originals, "-o", str(out)]) == 1
    assert "--overwrite" in capsys.readouterr().err
    assert out.read_bytes() == b"concurrent writer wins"
    assert not list(tmp_path.glob(".nexus-detail-*"))


def test_refuse_no_change_lossy_or_corrupt_file(originals, tmp_path, capsys):
    out = tmp_path / "absent.png"
    out_jpg = out.with_suffix(".jpg")
    assert nexus_cli.main([*originals, "-o", str(out_jpg)]) == 1
    assert "lossless" in capsys.readouterr().err
    patch = Path(originals[2])
    patch.write_bytes(b"bad PNG")
    assert nexus_cli.main([*originals, "-o", str(out)]) == 1
    assert "cannot identify" in capsys.readouterr().err
    originals[2] = originals[1]
    assert nexus_cli.main([*originals, "-o", str(out)]) == 1
    assert "did not change" in capsys.readouterr().err
    assert not out.exists() and not out_jpg.exists()
