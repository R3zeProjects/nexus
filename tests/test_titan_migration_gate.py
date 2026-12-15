"""Negative cases for the offline migration rehearsal. No user databases, pip or installed wheels."""

import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from scripts import verify_titan_migration as gate


def fake_wheel(tmp_path, version):
    path = tmp_path / f"nexus_simple-{version}-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            f"nexus_simple-{version}.dist-info/METADATA",
            f"Metadata-Version: 2.4\nName: nexus_simple\nVersion: {version}\n\n",
        )
    return path


def test_reject_swapped_pair_or_damaged_wheel_before_install(tmp_path):
    a = fake_wheel(tmp_path, "0.7.4")
    b = fake_wheel(tmp_path, "0.8.39")
    old, new = gate.digest(a), gate.digest(b)
    with pytest.raises(ValueError, match="wheel_version"):
        gate.wheel_info(a, old, "0.8.39")
    assert gate.wheel_info(b, new, "0.8.39")["version"] == "0.8.39"
    b.write_bytes(b.read_bytes()[:-2])
    with pytest.raises(ValueError, match="wheel_hash_mismatch"):
        gate.wheel_info(b, new, "0.8.39")


def test_failed_cli_verification_does_not_change_input_files(tmp_path):
    a = fake_wheel(tmp_path, "0.7.4")
    b = fake_wheel(tmp_path, "0.8.39")
    old, new = gate.digest(a), gate.digest(b)
    proc = subprocess.run(
        [
            sys.executable,
            "-IB",
            str(Path(gate.__file__).resolve()),
            "--baseline-wheel",
            str(a),
            "--baseline-sha256",
            old,
            "--candidate-wheel",
            str(b),
            "--candidate-sha256",
            old,
            "--candidate-version",
            "0.8.39",
        ],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        timeout=15,
    )
    assert proc.returncode == 1
    assert json.loads(proc.stdout)["reason"] == "wheel_hash_mismatch"
    assert (gate.digest(a), gate.digest(b)) == (old, new)
    assert set(tmp_path.iterdir()) == {a, b}


def test_damaged_snapshot_and_existing_destination_are_not_overwritten(tmp_path):
    source, backup, trial = (tmp_path / name for name in ("original", "backup", "trial"))
    source.mkdir()
    (source / "facts.db").write_bytes(b"synthetic-original")
    seal = gate.inventory(source)
    gate.copy_verified(source, backup, seal)
    (source / "facts.db").write_bytes(b"changed")
    assert gate.inventory(backup) == seal
    with pytest.raises(ValueError, match="snapshot_changed"):
        gate.copy_verified(source, trial, seal)
    assert not trial.exists()
    with pytest.raises(ValueError, match="destination_exists"):
        gate.copy_verified(backup, source, seal)
    assert (source / "facts.db").read_bytes() == b"changed"


@pytest.mark.parametrize("filename", ["facts.db-wal", "facts.db-shm", "facts.db-journal"])
def test_unclosed_fixture_is_not_a_snapshot(tmp_path, filename):
    (tmp_path / "facts.db").touch()
    (tmp_path / filename).touch()
    with pytest.raises(ValueError, match="unexpected_snapshot_files"):
        gate.inventory(tmp_path)
