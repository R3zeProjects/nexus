"""Read-only titan-a compatibility check. Uses local Git objects and one installed, pinned wheel."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import io
import json
import os
import re
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONTROL = {
    "README.md",
    "CHANGELOG.md",
    "CHANGELOG-RU.md",
    "TASK_PLAN.md",
    "docs/TITAN-A-ACCEPTANCE-MAP.ru.md",
    "docs/TITAN-A-ISA-PARITY.ru.md",
    "scripts/verify_titan_isa.py",
    "tests/test_titan_isa_parity.py",
    "docs/TITAN-A-COMPACT-PARITY.ru.md",
    "scripts/verify_titan_compact.py",
    "tests/test_titan_compact_parity.py",
    "docs/TITAN-A-MEMORY-PARITY.ru.md",
    "scripts/verify_titan_memory_cli.py",
    "scripts/_titan_cli_probe.py",
    "tests/test_titan_memory_parity.py",
    "docs/TITAN-A-RETRIEVAL-FRESHNESS.ru.md",
    "scripts/verify_titan_freshness.py",
    "tests/test_titan_freshness.py",
    "docs/TITAN-MIGRATION-GATE.ru.md",
    "scripts/verify_titan_migration.py",
    "tests/test_titan_migration_gate.py",
    "docs/TITAN-A-COMPAT.ru.md",
    "scripts/verify_titan_compat.py",
    "tests/test_titan_compat.py",
    "docs/TITAN-A-STUDIO.ru.md",
    "scripts/launch_titan_studio.py",
    "tests/test_titan_studio_launcher.py",
    "docs/TITAN-A-STUDIO-WHEEL-GATE.ru.md",
    "scripts/verify_titan_studio_wheel.py",
    "tests/test_titan_studio_wheel_gate.py",
    "docs/TITAN-A-PERF-ACCEPT-10.ru.md",
    "scripts/verify_titan_perf_acceptance.py",
    "tests/test_titan_perf_acceptance.py",
}
VERSIONS = {"pyproject.toml": b"version", "nexus_simple/__init__.py": b"__version__"}
PACKAGES = {"nexus_simple", "nexus_f04", "nexus_f05", "nexus_image", "nexus_studio"}
# The upstream build deliberately excludes this development log.
UNPACKAGED = {"nexus_simple/native/acsoe/VERIFICATION_0_2_0.log"}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def git(*args):
    """No refresh writes, replacement objects or implicit network fetches."""
    env = dict(os.environ, GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL="", GIT_TERMINAL_PROMPT="0")
    for setting in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        env.pop(setting, None)
    proc = subprocess.run(
        ["git", "--no-optional-locks", "--no-replace-objects", "-c", "core.fsmonitor=false", *args],
        cwd=ROOT,
        check=False,
        capture_output=True,
        timeout=30,
        env=env,
    )
    require(proc.returncode == 0, "git_failed:" + args[0])
    return proc.stdout


def revision(ref):
    return git("rev-parse", "--verify", ref + "^{commit}").decode("ascii").strip()


def snapshot(ref):
    entries = {}
    for entry in git("ls-tree", "-r", "-z", "--full-tree", ref).split(b"\0"):
        if entry:
            key, name = entry.split(b"\t", 1)
            mode, _, oid = key.decode("ascii").split()
            entries[os.fsdecode(name)] = (mode, oid)
    return entries


def changed(before, after):
    return sorted(name for name in before.keys() | after.keys() if before.get(name) != after.get(name))


def upstream(pins, report):
    observed = {name: revision("refs/remotes/origin/" + name) for name in pins}
    report["observed"] = observed
    drift = {}
    for name, pin in pins.items():
        require(re.fullmatch("[a-f0-9]{40}", pin), "full_sha_required:" + name)
        require(revision(pin) == pin, "pin_not_commit:" + name)
        if observed[name] != pin:
            drift[name] = changed(snapshot(pin), snapshot(observed[name]))
    report["upstream_drift"] = drift
    require(not drift, "upstream_changed")


def version(tree):
    values = set()
    for path, key in VERSIONS.items():
        require(path in tree and tree[path][0] == "100644", "version_file:" + path)
        data = git("cat-file", "blob", tree[path][1])
        hits = re.findall(rb"^" + key + rb' = "(0\.8\.(?:0|[1-9][0-9]*))"$', data, re.MULTILINE)
        require(len(hits) == 1, "version_assignment:" + path)
        values.add(hits[0].decode("ascii"))
    require(len(values) == 1, "version_disagreement")
    return values.pop()


def check_delta(parent, candidate, report):
    delta = report["changed"] = changed(parent, candidate)
    old, new = version(parent), version(candidate)
    report["versions"] = {"Titan": old, "candidate": new}
    require(int(new.split(".")[-1]) >= int(old.split(".")[-1]), "version_downgrade")
    blocked = []
    for path in delta:
        if path in VERSIONS:
            before = git("cat-file", "blob", parent[path][1])
            after = git("cat-file", "blob", candidate[path][1])
            key = VERSIONS[path] + b' = "'
            expected = re.sub(
                rb"^" + key + re.escape(old.encode()) + rb'"$',
                key + new.encode() + b'"',
                before,
                count=1,
                flags=re.MULTILINE,
            )
            if after == expected:
                continue
        if (
            path in CONTROL
            and path in candidate
            and candidate[path][0] == "100644"
            and (path not in parent or parent[path][0] == "100644")
        ):
            continue
        blocked.append(path)
    report["blocked"] = blocked
    require(not blocked, "unexpected_changes")
    return new


def source_tree(pins, report):
    upstream(pins, report)
    head = report["candidate"] = revision("HEAD")
    require(not git("status", "--porcelain", "--untracked-files=normal"), "dirty_tree")
    for tip in (pins["Titan"], head):
        require(git("merge-base", pins["main"], tip).decode().strip() == pins["main"], "main_not_ancestor")
    parent, candidate = snapshot(pins["Titan"]), snapshot(head)
    report["main_to_titan_paths"] = len(changed(snapshot(pins["main"]), parent))
    return candidate, check_delta(parent, candidate, report)


def payload(wheel, pin, tree, expected_version, installed):
    require(wheel.is_file() and wheel.suffix == ".whl", "wheel_required")
    data = wheel.read_bytes()
    require(hashlib.sha256(data).hexdigest() == pin, "wheel_hash_mismatch")
    info = f"nexus_simple-{expected_version}.dist-info/"
    expected = {p for p in tree if p.partition("/")[0] in PACKAGES} - UNPACKAGED
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)), "duplicate_wheel_entry")
        actual = {p for p in names if not p.startswith(info)}
        require(expected and actual == expected, "wheel_inventory")
        require(info + "METADATA" in names and info + "entry_points.txt" in names, "wheel_metadata")
        local = {
            path.relative_to(installed).as_posix()
            for package in PACKAGES
            for path in (installed / package).rglob("*")
            if path.is_file() and "__pycache__" not in path.relative_to(installed).parts
        }
        require(local == actual, "installation_inventory")
        for name in sorted(names):
            content = archive.read(name)
            if name in actual:
                blob = b"blob %d\0" % len(content) + content
                require(
                    tree[name][1] == hashlib.sha1(blob, usedforsecurity=False).hexdigest(),
                    "wheel_blob:" + name,
                )
            if name != info + "RECORD":  # An installer rewrites RECORD for generated files.
                path = (installed / name).resolve()
                require(
                    path.is_relative_to(installed) and path.is_file() and path.read_bytes() == content,
                    "installation_mismatch:" + name,
                )
    return len(actual)


def public_smoke(expected_version, installed):
    import nexus_f05
    import nexus_simple
    from nexus_f05 import merge_ids
    from nexus_simple import NexusMemory, chunk_text

    for module in (nexus_simple, nexus_f05):
        require(
            Path(module.__file__).resolve() == installed / module.__name__ / "__init__.py", "wrong_import"
        )
    require(nexus_simple.__version__ == expected_version, "python_version")
    cli = subprocess.run(
        [sys.executable, "-IB", "-m", "nexus_simple.nexus_cli", "--version"],
        capture_output=True,
        timeout=30,
        check=True,
        encoding="utf-8",
    ).stdout.strip()
    require(cli == f"nexus {expected_version}", "cli_version")
    require(chunk_text("Синяя линия") == ["Синяя линия"], "chunk_text")
    require(merge_ids([5, 4], [4]).rows[0].turn_id == 4, "merge_ids")
    with NexusMemory(save_dir=None, use_bpcn=False, embed_provider="hash_offline") as memory:
        memory.ingest("Sensor Zorb | primary code = Q7-verified")
        row = memory.ask_context("What is Sensor Zorb primary code?")
        require(row.retrieved_value == "Q7-verified" and row.revision == 1, "memory_recall")
    return {
        "cli": cli,
        "chunks": 1,
        "first_turn_id": 4,
        "retrieved_value": row.retrieved_value,
        "revision": row.revision,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", required=True, help="Pinned full main commit SHA")
    parser.add_argument("--titan", required=True, help="Pinned full Titan commit SHA")
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    pins = {"Titan": args.titan, "main": args.main}
    report = {
        "gate": "T-A-COMPAT-CHECK",
        "pins": pins,
        "wheel_sha256": args.sha256,
        "result": "FAIL",
        "smoke": "NOT RUN",
        "utc": datetime.now(timezone.utc).isoformat(),
    }
    try:
        tree, expected = source_tree(pins, report)
        require(
            sys.flags.isolated and sys.flags.dont_write_bytecode and sys.prefix != sys.base_prefix,
            "use_venv_python_-IB",
        )
        dist = importlib.metadata.distribution("nexus_simple")
        installed = Path(dist.locate_file("")).resolve()
        require(installed.is_relative_to(Path(sys.prefix).resolve()), "wrong_environment")
        require(dist.version == expected, "installed_version")
        report["payload_files"] = payload(args.wheel, args.sha256, tree, expected, installed)
        report["smoke"] = "FAIL"
        report["smoke"] = public_smoke(expected, installed)
        upstream(pins, report)
        require(
            revision("HEAD") == report["candidate"]
            and not git("status", "--porcelain", "--untracked-files=normal"),
            "checkout_changed",
        )
        report["result"] = "PASS"
    except (
        ValueError,
        KeyError,
        OSError,
        RuntimeError,
        ImportError,
        AttributeError,
        IndexError,
        subprocess.SubprocessError,
        zipfile.BadZipFile,
    ) as exc:
        report["reason"] = str(exc) if type(exc) is ValueError else type(exc).__name__
    print(json.dumps(report, sort_keys=True))
    return int(report["result"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
