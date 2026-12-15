"""Public Studio commands must parse before importing any optional packages."""

import os
import subprocess
import sys
from pathlib import Path


def minimal(*args):
    # -S plus a clean module search path simulates the minimal distribution.
    return subprocess.run(
        [sys.executable, "-S", "-m", *args],
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "PYTHONPATH": "", "PYTHONIOENCODING": "utf-8"},
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=False,
        timeout=15,
    )


def test_studio_module_help_before_import(tmp_path):
    result = minimal("nexus_studio", "--data-dir", str(tmp_path / "empty"), "--help")
    assert result.returncode == 0, result.stderr
    assert "--workspace" in result.stdout and "--no-browser" in result.stdout
    assert not list(tmp_path.iterdir())


def test_minimal_module_action_explains_wheel_extras(tmp_path):
    result = minimal("nexus_studio", "--data-dir", str(tmp_path / "empty"), "--no-browser")
    assert result.returncode == 1
    assert "numpy" in result.stderr and "python -m pip install" in result.stderr
    assert "Pillow" in result.stderr and "scipy" in result.stderr
    assert "Traceback" not in result.stderr and " -e " not in result.stderr
    assert not list(tmp_path.iterdir())


def test_other_import_failure_does_not_blame_extras(monkeypatch, capsys):
    from nexus_studio.__main__ import main

    monkeypatch.setitem(sys.modules, "nexus_studio.server", None)
    assert main(["--no-browser"]) == 1
    error = capsys.readouterr().err
    assert "nexus_studio.server" in error and "pip install" not in error
