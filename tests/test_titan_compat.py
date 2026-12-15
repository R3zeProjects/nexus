"""Synthetic repositories only. No external refs, user checkout, pip, weights or network."""

import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import verify_titan_compat as gate


def git(*args):
    return subprocess.run(
        [
            "git",
            "-c",
            "user.name=Local",
            "-c",
            "user.email=local@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.autocrlf=false",
            *args,
        ],
        cwd=gate.ROOT,
        check=True,
        capture_output=True,
        timeout=15,
    ).stdout


def commit():
    git("add", "-A")
    git("commit", "-qm", "synthetic")
    return gate.revision("HEAD")


@pytest.fixture
def pins(tmp_path, monkeypatch):
    repo = tmp_path / "synthetic"
    repo.mkdir()
    monkeypatch.setattr(gate, "ROOT", repo)
    git("init", "-q")
    (repo / "README.md").write_text("main")
    main = commit()
    (repo / "nexus_simple").mkdir()
    (repo / "nexus_simple/runtime.py").write_text("flag = False\n")
    for path, key in gate.VERSIONS.items():
        (repo / path).write_bytes(key + b' = "0.8.39"\n')
    titan = commit()
    refs = {"main": main, "Titan": titan}
    for ref, sha in refs.items():
        git("update-ref", "refs/remotes/origin/" + ref, sha)
    for path, key in gate.VERSIONS.items():
        (repo / path).write_bytes(key + b' = "0.8.41"\n')
    (repo / "README.md").write_text("candidate")
    commit()
    return refs


def test_pinned_delta_keeps_checkout_and_refs_unchanged(pins):
    before = git("show-ref"), (gate.ROOT / ".git/index").read_bytes()
    report = {}
    _, version = gate.source_tree(pins, report)
    assert version == "0.8.41" and report["blocked"] == []
    assert set(report["changed"]) == {"README.md", *gate.VERSIONS}
    assert (git("show-ref"), (gate.ROOT / ".git/index").read_bytes()) == before
    assert git("status", "--porcelain") == b""


@pytest.mark.parametrize("path", ["nexus_simple/runtime.py", "nexus_simple/__init__.py", "pyproject.toml"])
def test_blocks_even_one_extra_runtime_line_in_version_file(pins, path):
    with (gate.ROOT / path).open("ab") as out:
        out.write(b"flag = True\n")
    commit()
    report = {}
    with pytest.raises(ValueError, match="unexpected_changes"):
        gate.source_tree(pins, report)
    assert report["blocked"] == [path]


def test_deletions_symlinks_and_new_scripts_are_not_controls(pins):
    parent = gate.snapshot(pins["Titan"])
    tree = gate.snapshot("HEAD")
    del tree["nexus_simple/runtime.py"]
    tree["README.md"] = ("120000", tree["README.md"][1])
    tree["scripts/unlisted.py"] = tree["pyproject.toml"]
    report = {}
    with pytest.raises(ValueError, match="unexpected_changes"):
        gate.check_delta(parent, tree, report)
    assert report["blocked"] == ["README.md", "nexus_simple/runtime.py", "scripts/unlisted.py"]


def test_shared_helper_allowlist_is_exact_and_regular(pins):
    parent = gate.snapshot(pins["Titan"])
    tree = gate.snapshot("HEAD")
    path = "scripts/_titan_cli_probe.py"
    tree[path] = ("100644", tree["README.md"][1])
    report = {}
    assert gate.check_delta(parent, tree, report) == "0.8.41"
    assert report["blocked"] == []
    for mode in ("100755", "120000"):
        wrong = dict(tree)
        wrong[path] = (mode, tree[path][1])
        with pytest.raises(ValueError, match="unexpected_changes"):
            gate.check_delta(parent, wrong, report)
        assert report["blocked"] == [path]

    tree["scripts/_titan_cli_probe_copy.py"] = tree[path]
    with pytest.raises(ValueError, match="unexpected_changes"):
        gate.check_delta(parent, tree, report)
    assert report["blocked"] == ["scripts/_titan_cli_probe_copy.py"]


def test_dirty_tree_wrong_pin_and_mismatched_metadata(pins):
    (gate.ROOT / "pyproject.toml").write_bytes(b'version = "0.8.42"\n')
    with pytest.raises(ValueError, match="dirty_tree"):
        gate.source_tree(pins, {})
    with pytest.raises(ValueError, match="full_sha_required"):
        gate.source_tree(dict(pins, Titan="HEAD"), {})
    commit()
    with pytest.raises(ValueError, match="version_disagreement"):
        gate.source_tree(pins, {})


def test_ref_drift_reports_files_but_does_not_replace_pins_or_run_wheel(pins, monkeypatch, capsys):
    old = pins.copy()
    head = gate.revision("HEAD")
    git("update-ref", "refs/remotes/origin/Titan", head)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compat",
            "--main",
            pins["main"],
            "--titan",
            pins["Titan"],
            "--wheel",
            "absent.whl",
            "--sha256",
            "0" * 64,
        ],
    )
    assert gate.main() == 1
    report = json.loads(capsys.readouterr().out)
    assert report["reason"] == "upstream_changed" and report["smoke"] == "NOT RUN"
    assert report["pins"] == old and report["observed"]["Titan"] == head
    assert set(report["upstream_drift"]["Titan"]) == {"README.md", *gate.VERSIONS}
    assert gate.revision("refs/remotes/origin/Titan") == head


def test_wrong_main_ancestry_fails_even_if_ref_matches(pins):
    head = gate.revision("HEAD")
    git("update-ref", "refs/remotes/origin/main", head)
    with pytest.raises(ValueError, match="main_not_ancestor"):
        gate.source_tree(dict(pins, main=head), {})


def test_wheel_and_installed_bytes_match_commit_not_only_version(pins, tmp_path):
    tree, version = gate.source_tree(pins, {})
    target = tmp_path / "installed"
    wheel = tmp_path / "fixture.whl"
    files = {path: (gate.ROOT / path).read_bytes() for path in tree if path.startswith("nexus_simple/")}
    for name in ("METADATA", "entry_points.txt"):
        files[f"nexus_simple-{version}.dist-info/{name}"] = b"fixture"
    with zipfile.ZipFile(wheel, "w") as archive:
        for path, data in files.items():
            archive.writestr(path, data)
            (target / path).parent.mkdir(parents=True, exist_ok=True)
            (target / path).write_bytes(data)
    pin = hashlib.sha256(wheel.read_bytes()).hexdigest()
    assert gate.payload(wheel, pin, tree, version, target) == 2
    with pytest.raises(ValueError, match="wheel_hash_mismatch"):
        gate.payload(wheel, "0" * 64, tree, version, target)
    extra = target / "nexus_simple/stale.py"
    extra.touch()
    with pytest.raises(ValueError, match="installation_inventory"):
        gate.payload(wheel, pin, tree, version, target)
    extra.unlink()
    path = "nexus_simple/runtime.py"
    (target / path).write_bytes(b"edited")
    with pytest.raises(ValueError, match="installation_mismatch"):
        gate.payload(wheel, pin, tree, version, target)
    tree[path] = ("100644", "0" * 40)
    with pytest.raises(ValueError, match="wheel_blob"):
        gate.payload(wheel, pin, tree, version, target)
    del tree[path]
    with pytest.raises(ValueError, match="wheel_inventory"):
        gate.payload(wheel, pin, tree, version, target)


def test_smoke_checks_returned_rank_not_only_import(monkeypatch):
    import nexus_f05
    import nexus_simple

    monkeypatch.setattr(
        subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout=f"nexus {nexus_simple.__version__}")
    )
    monkeypatch.setattr(
        nexus_f05, "merge_ids", lambda *args: SimpleNamespace(rows=[SimpleNamespace(turn_id=5)])
    )
    with pytest.raises(ValueError, match="merge_ids"):
        gate.public_smoke(nexus_simple.__version__, Path(nexus_simple.__file__).resolve().parents[1])
