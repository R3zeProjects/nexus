"""Launcher contracts using synthetic package metadata; no downloads or Studio server."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from scripts import launch_titan_studio as app


def test_standalone_help_and_missing_wheel_without_site_packages(tmp_path):
    cmd = [sys.executable, "-ISB", "-X", "utf8", str(Path(app.__file__).resolve())]
    for args, code in [(["--help"], 0), (["--check", "--json"], 1)]:
        result = subprocess.run(
            [*cmd, *args], cwd=tmp_path, encoding="utf-8", check=False, capture_output=True, timeout=15
        )
        assert result.returncode == code and not result.stderr
        if code:
            assert json.loads(result.stdout)["reason"] == "wheel_not_installed"
        else:
            assert "--check" in result.stdout and "--no-browser" in result.stdout
        assert not list(tmp_path.iterdir())


@pytest.fixture
def installed(tmp_path, monkeypatch):
    folder = tmp_path / "nexus_studio"
    folder.mkdir()
    (folder / "__init__.py").touch()
    (folder / "__main__.py").touch()
    versions = {"numpy": "1.24", "Pillow": "10.0.0", "scipy": "1.11.0.post1"}
    dist = SimpleNamespace(version="0.8.41", locate_file=lambda name: tmp_path / name)

    def metadata_version(name):
        if name not in versions:
            raise app.metadata.PackageNotFoundError(name)
        return versions[name]

    monkeypatch.setattr(app.metadata, "distribution", lambda name: dist)
    monkeypatch.setattr(app.metadata, "version", metadata_version)
    monkeypatch.setattr(
        app.importlib.util, "find_spec", lambda name: SimpleNamespace(origin=folder / "__init__.py")
    )
    monkeypatch.setattr(app.importlib, "import_module", lambda name: SimpleNamespace(main=lambda: None))
    return versions


def test_missing_and_outdated_are_listed_without_installing(installed, monkeypatch, capsys, tmp_path):
    del installed["Pillow"]
    installed["numpy"] = "1.9.9"
    monkeypatch.setattr(app, "execute", lambda args: pytest.fail(str(args)))
    monkeypatch.setattr(app.socket, "socket", lambda: pytest.fail("unexpected bind"))
    data = tmp_path / "empty"
    assert app.main(["--check", "--json", "--data-dir", str(data)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert [row["status"] for row in report["dependencies"]] == ["outdated", "missing", "ok"]
    assert report["suggestion"] == 'python -m pip install "numpy>=1.24" "Pillow>=10.0"'
    assert app.main(["--no-browser", "--data-dir", str(data)]) == 1
    assert "Pillow" in capsys.readouterr().err
    assert not data.exists()


def test_version_and_import_errors_are_not_misdiagnosed_as_missing(installed, monkeypatch):
    installed["scipy"] = "1.11.0rc1"

    def broken(name):
        if name == "PIL.Image":
            raise ImportError("binary mismatch")
        return SimpleNamespace()

    monkeypatch.setattr(app.importlib, "import_module", broken)
    report = app.preflight()
    assert [row["status"] for row in report["dependencies"]] == ["ok", "import_failed", "unverified_version"]
    assert "binary mismatch" in app.explain(report) and "suggestion" not in report


def test_studio_error_does_not_blame_dependencies(installed, monkeypatch):
    def broken(name):
        if name == "nexus_studio.__main__":
            raise ImportError("missing internal module")
        return SimpleNamespace()

    monkeypatch.setattr(app.importlib, "import_module", broken)
    report = app.preflight()
    assert report["reason"] == "studio_import_failed" and "pip install" not in app.explain(report)


def test_refuse_different_import_origin(installed, tmp_path, monkeypatch):
    other = tmp_path / "other" / "__init__.py"
    monkeypatch.setattr(app.importlib.util, "find_spec", lambda name: SimpleNamespace(origin=other))
    assert app.preflight()["reason"] == "studio_not_in_wheel"


@pytest.mark.parametrize("args", [["--json"], ["--port", "0"], ["--port", "65536"], ["--host", "0.0.0.0"]])
def test_bad_flags_rejected_before_probe(args, monkeypatch):
    monkeypatch.setattr(app, "preflight", lambda: pytest.fail("unexpected probe"))
    with pytest.raises(SystemExit) as exc:
        app.main(args)
    assert exc.value.code == 2


def test_check_success_has_no_launch_no_bind_and_no_write(installed, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(app, "execute", lambda args: pytest.fail(str(args)))
    monkeypatch.setattr(app.socket, "socket", lambda: pytest.fail("unexpected bind"))
    data = tmp_path / "empty"
    assert app.main(["--check", "--json", "--data-dir", str(data)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ready"] and report["version"] == "0.8.41" and not data.exists()


def test_occupied_port_before_config_or_launch(installed, monkeypatch, capsys, tmp_path):
    def busy():
        raise OSError("address in use")

    monkeypatch.setattr(app, "execute", lambda args: pytest.fail(str(args)))
    monkeypatch.setattr(app.socket, "socket", busy)
    data = tmp_path / "empty"
    assert app.main(["--port", "9321", "--data-dir", str(data)]) == 1
    assert "9321" in capsys.readouterr().err
    assert not data.exists()


def test_passes_explicit_paths_as_single_args_and_propagates_exit_code(installed, monkeypatch, tmp_path):
    received = []
    data = tmp_path / "Данные проекта"
    workspace = tmp_path / "Тест проект"
    workspace.mkdir()
    monkeypatch.setattr(app, "execute", lambda args: received.extend(args) or 7)
    sock = MagicMock()
    monkeypatch.setattr(app.socket, "socket", lambda: sock)
    argv = ["--workspace", str(workspace), "--data-dir", str(data), "--port", "9321", "--no-browser"]
    assert app.main(argv) == 7
    sock.__enter__.return_value.bind.assert_called_once_with(("127.0.0.1", 9321))
    assert received == [
        "-m",
        "nexus_studio",
        "--host",
        "127.0.0.1",
        "--port",
        "9321",
        "--workspace",
        str(workspace.resolve()),
        "--data-dir",
        str(data.resolve()),
        "--no-browser",
    ]
    assert not data.exists()
