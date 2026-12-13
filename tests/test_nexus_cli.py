"""Offline unit tests for the unified `nexus` CLI (`nexus_simple.nexus_cli`)."""

from __future__ import annotations

import json
from pathlib import Path

from nexus_simple import nexus_cli


def test_nexus_doctor_json_and_text(capsys):
    rc = nexus_cli.main(["doctor", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["nexus_version"]
    assert payload["cpu_isa"]["tier"] in ("avx512", "avx2", "avx", "sse42", "arm64")
    assert payload["recommended_image_profile"] in ("nano", "ultra", "eco", "max_speed")

    rc2 = nexus_cli.main(["doctor"])
    assert rc2 == 0
    txt = capsys.readouterr().out
    assert "Environment Doctor" in txt
    assert "CPU ISA" in txt


def test_nexus_download_engine_cli_invokes_downloader(tmp_path: Path, monkeypatch, capsys):
    captured: dict[str, object] = {}

    def fake_download(dest: Path, **kwargs):
        captured["dest"] = dest
        captured.update(kwargs)
        return {
            "asset": "nexus-engine-linux-x86_64-avx2",
            "selected_tier": "avx2",
            "sha256_verified": True,
            "smoke_tested": True,
            "path": str(dest),
        }

    monkeypatch.setattr(nexus_cli, "download_engine_for_host", fake_download)
    out_bin = tmp_path / "nexus-engine"
    rc = nexus_cli.main(
        ["download-engine", "--version", "v0.7.3", "--isa", "avx2", "--dest", str(out_bin), "--json"]
    )
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["selected_tier"] == "avx2"
    assert captured["version"] == "v0.7.3"
    assert captured["isa"] == "avx2"
