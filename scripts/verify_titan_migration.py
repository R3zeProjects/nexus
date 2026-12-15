"""Offline, synthetic migration rehearsal. Never accepts a user database or edits an existing environment."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from email.parser import BytesParser
from pathlib import Path

BASE = "0.7.4"
OLD = ("Sensor Zorb", "Q7-verified")
NEW = ("Signal Orion", "T8-второй")
_API = """
import importlib.metadata as md
import json, sys
from pathlib import Path
import nexus_simple
from nexus_simple import NexusMemory
if not (sys.flags.isolated and sys.prefix != sys.base_prefix
        and Path(nexus_simple.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
        and md.version("nexus_simple") == nexus_simple.__version__ == sys.argv[1]):
    raise RuntimeError("unexpected installed package")
with NexusMemory(save_dir=sys.argv[2], use_bpcn=False, embed_provider="hash_offline") as memory:
    row = memory.ask_context(sys.argv[3])
    print(json.dumps({"retrieved_value": row.retrieved_value, "revision": row.revision,
                      "prompt_context": row.prompt_context, "facts": memory.stats()["fact_store"]["count"]}))
"""


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wheel_info(path, pin, version):
    """Check trusted identity and role before any installation."""
    require(path.is_file() and path.suffix == ".whl", "wheel_required")
    require(re.fullmatch("[0-9a-f]{64}", pin) and digest(path) == pin, "wheel_hash_mismatch")
    with zipfile.ZipFile(path) as wheel:
        entries = [p for p in wheel.infolist() if p.filename.endswith(".dist-info/METADATA")]
        require(len(entries) == 1, "wheel_metadata")
        meta = BytesParser().parsebytes(wheel.read(entries[0]), headersonly=True)
        require(meta.get_all("Name") == ["nexus_simple"], "wheel_package")
        require(meta.get_all("Version") == [version], "wheel_version")
        require(wheel.testzip() is None, "wheel_corrupt")
        return {
            "version": version,
            "filename": path.name,
            "sha256": pin,
            "metadata_zip_date": datetime(*entries[0].date_time).isoformat(),
        }


def inventory(root):
    """Only closed, flat SQLite stores produced by this fixture; no sidecars or links."""
    files = sorted(root.iterdir())
    require(
        files and all(p.is_file() and not p.is_symlink() and p.suffix == ".db" for p in files),
        "unexpected_snapshot_files",
    )
    return {p.name: digest(p) for p in files}


def copy_verified(source, target, expected):
    require(inventory(source) == expected, "snapshot_changed")
    require(not target.exists() and not target.is_symlink(), "destination_exists")
    shutil.copytree(source, target)
    require(inventory(target) == expected and inventory(source) == expected, "copy_changed")


def refused(reason, action, *args):
    try:
        action(*args)
    except ValueError as exc:
        if str(exc) == reason:
            return reason
        raise
    raise RuntimeError(f"expected refusal: {reason}")


def run(python, cwd, *args):
    proc = subprocess.run(
        [str(python), "-IB", "-X", "utf8", *map(str, args)],
        cwd=cwd,
        check=True,
        encoding="utf-8",
        capture_output=True,
        timeout=120,
    )
    return proc.stdout.strip()


def install(root, key, wheel_path, version):
    destination = root / key
    run(sys.executable, root, "-m", "venv", destination)
    python = destination / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    run(
        python,
        root,
        "-m",
        "pip",
        "--isolated",
        "--disable-pip-version-check",
        "install",
        "--no-index",
        "--no-cache-dir",
        "--no-deps",
        wheel_path,
    )
    cli_version = run(python, root, "-m", "nexus_simple.nexus_cli", "--version")
    require(cli_version == f"nexus {version}", "wrong_cli_version")
    return python


def memory(python, data, *args):
    return json.loads(
        run(
            python,
            data.parent,
            "-m",
            "nexus_simple.nexus_cli",
            "memory",
            "--save-dir",
            data,
            "--embed-provider",
            "hash_offline",
            "--no-bpcn",
            *args,
        )
    )


def ingest(python, data, fact, count):
    row = memory(python, data, "ingest", "--text", f"{fact[0]} | primary code = {fact[1]}")
    require(row["status"] == "written" and row["stats"]["fact_store"]["count"] == count, "write_failed")


def read(python, version, data, fact, revision, count):
    """CLI and Python API each open their own process: no in-memory state can satisfy a reopen."""
    question = f"What is {fact[0]} primary code?"
    cli = memory(python, data, "ask-context", question)
    api = json.loads(run(python, data.parent, "-c", _API, version, data, question))
    require(api["facts"] == count, "wrong_fact_count")
    for result in (cli, api):
        if revision is None:
            require(
                result["retrieved_value"] is None and fact[1] not in result["prompt_context"],
                "unexpected_new_record",
            )
        else:
            require(
                result["retrieved_value"] == fact[1]
                and result["revision"] == revision
                and fact[1] in result["prompt_context"],
                "wrong_record",
            )


def trial(python, version, data):
    read(python, version, data, OLD, 1, 1)
    ingest(python, data, NEW, 2)
    read(python, version, data, OLD, 1, 2)
    read(python, version, data, NEW, 2, 2)
    return {"first_read": 1, "after_reopen": 2, "revisions": [1, 2]}


def rehearse(args, root):
    version = args.candidate_version
    require(re.fullmatch(r"0\.8\.(0|[1-9][0-9]*)", version), "expected_titan_version")
    # Freeze the inputs before validating them. Install only the verified private copies.
    old, new = root / "baseline", root / "candidate"
    for folder, source in ((old, args.baseline_wheel), (new, args.candidate_wheel)):
        folder.mkdir()
        shutil.copyfile(source, folder / source.name)
    a, b = old / args.baseline_wheel.name, new / args.candidate_wheel.name
    baseline = wheel_info(a, args.baseline_sha256, BASE)
    candidate = wheel_info(b, args.candidate_sha256, version)
    negatives = {
        "swapped": refused("wheel_version", wheel_info, a, args.baseline_sha256, version),
        "wrong_pin": refused("wheel_hash_mismatch", wheel_info, b, args.baseline_sha256, version),
    }
    source, backup = root / "original", root / "backup"
    control, upgrade, rollback = root / "control", root / "upgrade", root / "rollback"
    original = install(root, "old-env", a, BASE)
    current = install(root, "new-env", b, version)
    ingest(original, source, OLD, 1)
    read(original, BASE, source, OLD, 1, 1)
    seal = inventory(source)
    required = {f"{name}_default.db" for name in ("facts", "vectors", "tiered", "working", "intents")}
    require(required <= seal.keys(), "missing_source_files")
    copy_verified(source, backup, seal)
    copy_verified(backup, control, seal)
    copy_verified(backup, upgrade, seal)
    before = trial(original, BASE, control)
    after = trial(current, version, upgrade)
    upgraded = inventory(upgrade)
    require(upgraded != seal, "upgrade_not_persisted")

    bad = root / "corrupt"
    copy_verified(backup, bad, seal)
    (bad / next(iter(seal))).write_bytes(b"synthetic-damage")
    negatives["corrupt"] = refused("snapshot_changed", copy_verified, bad, rollback, seal)
    require(not rollback.exists(), "unexpected_restore")
    negatives["collision"] = refused("destination_exists", copy_verified, backup, upgrade, seal)
    require(inventory(upgrade) == upgraded, "trial_overwritten")

    # A rollback restores the old snapshot to a third location; no in-place downgrade is implied.
    copy_verified(backup, rollback, seal)
    restored = inventory(rollback)
    read(original, BASE, rollback, OLD, 1, 1)
    read(original, BASE, rollback, NEW, None, 1)
    require(inventory(source) == inventory(backup) == seal, "source_or_backup_changed")
    require(inventory(upgrade) == upgraded, "upgrade_changed_during_rollback")
    return {
        "gate": "T-FINAL-MIGRATION-GATE",
        "result": "PASS",
        "synthetic": True,
        "utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "baseline": baseline,
        "candidate": candidate,
        "control": before,
        "trial": after,
        "rollback": {"facts": 1, "new_record_absent": True},
        "refusals": negatives,
        "source_sha256": seal,
        "backup_sha256": inventory(backup),
        "trial_sha256": upgraded,
        "rollback_before_open_sha256": restored,
        "source_and_backup_unchanged": True,
        "trial_preserved": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate"):
        parser.add_argument(f"--{name}-wheel", type=Path, required=True)
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--candidate-version", required=True)
    args = parser.parse_args()
    try:
        with tempfile.TemporaryDirectory(prefix="titan-migration-") as work:
            result = rehearse(args, Path(work))
    except (
        ValueError,
        KeyError,
        OSError,
        RuntimeError,
        subprocess.SubprocessError,
        zipfile.BadZipFile,
    ) as exc:
        reason = str(exc) if type(exc) in (ValueError, RuntimeError) else type(exc).__name__
        print(json.dumps({"gate": "T-FINAL-MIGRATION-GATE", "result": "FAIL", "reason": reason}))
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
