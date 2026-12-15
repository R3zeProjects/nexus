"""Linux gate for two independently built kits and one clean installed Titan wheel."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

import nexus_simple
from nexus_simple.joined_engine import JoinedEngine
from nexus_simple.standalone import TitanError

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_SHA256 = "fd93753d65f3ed8e3904c4dbd221e24db1fb5175b1dad1dc88ce65b315e66a00"
EXPECTED = {"output": "AAA", "token_ids": [260, 260, 260], "finish_reason": "length"}


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _reaped(pid):
    try:
        os.waitpid(pid, os.WNOHANG)
    except ChildProcessError:
        return
    raise AssertionError("an attempted joined worker was not reaped")


def _call(lock, pin, model, profile, path_candidate):
    cli = Path(sys.executable).parent / "nexus"
    env = os.environ.copy()
    # A usable different worker is present even in the negative runs. Do not select it.
    env["PATH"] = str(path_candidate.parent) + os.pathsep + env.get("PATH", "")
    env["NEXUS_ENGINE_BIN"] = str(path_candidate)
    return subprocess.run(
        [str(cli), "joined", "--lock", str(lock), "--lock-sha256", pin, "--model", str(model),
         "--profile", profile, "--max-tokens", "3", "--timeout-ms", "5000", "--json", "X"],
        capture_output=True, text=True, env=env, timeout=30, check=False,
    )


def _exercise(lock, pin, model, titan, engine, fallback):
    selection = JoinedEngine(lock=lock, lock_sha256=pin)
    assert selection.titan_commit == titan and selection.engine_commit == engine
    assert selection.worker_sha256 == _hash(selection.worker)
    for profile in ("direct", "staged"):
        with selection.open(model=model, profile=profile, startup_timeout_ms=5000) as client:
            pid = client.pid
            assert pid and os.path.samefile(f"/proc/{pid}/exe", selection.worker)
            assert client.ready.protocol == "titan-session/2" and client.ready.profile == profile
            assert client.worker_sha256 == selection.worker_sha256 and client.status().completed == 0
            pieces = []
            answer = client.generate("X", max_tokens=3, timeout_ms=5000, on_bytes=pieces.append)
            assert {
                "output": answer.output, "token_ids": list(answer.token_ids), "finish_reason": answer.finish_reason,
            } == EXPECTED
            assert b"".join(pieces) == b"AAA" and client.status().completed == 1
        assert client.pid is None
        _reaped(pid)
        result = _call(lock, pin, model, profile, fallback)
        assert result.returncode == 0 and not result.stderr, result.stderr
        assert json.loads(result.stdout) == {
            **EXPECTED, "profile": profile, "protocol": "titan-session/2",
            "titan_commit": titan, "engine_commit": engine, "worker": str(selection.worker),
            "worker_sha256": selection.worker_sha256,
        }
    return selection


def _reject(lock, pin, model, code, fallback):
    try:
        with JoinedEngine(lock=lock, lock_sha256=pin).open(model=model, startup_timeout_ms=5000):
            raise AssertionError("a rejected kit must not open another worker")
    except TitanError as error:
        assert error.code == code, (error.code, code)
    _reaped(-1)
    result = _call(lock, pin, model, "direct", fallback)
    assert result.returncode == 1 and not result.stdout and result.stderr == f"nexus joined: {code}\n", result


def _kit(parent, row, worker):
    parent.mkdir()
    target = parent / "worker/bin/nexus-titan"
    target.parent.mkdir(parents=True)
    shutil.copy2(worker, target)
    lock = parent / "join-lock.json"
    lock.write_text(json.dumps(row) + "\n", encoding="ascii")
    return lock, _hash(lock)


def main():
    if not __debug__ or not sys.flags.isolated or sys.platform != "linux" or "PYTHONPATH" in os.environ:
        raise RuntimeError("run Linux Python -I with assertions enabled and no PYTHONPATH")
    installed = Path(nexus_simple.__file__).resolve()
    if (
        installed.is_relative_to(ROOT)
        or Path.cwd().is_relative_to(ROOT)
        or not installed.is_relative_to(Path(sys.prefix).resolve())
    ):
        raise RuntimeError("run outside the source checkout from a clean installed wheel")
    assert version("nexus_simple") == nexus_simple.__version__
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for which in ("candidate", "previous"):
        parser.add_argument(f"--{which}-lock", type=Path, required=True)
        parser.add_argument(f"--{which}-lock-sha256", required=True)
        parser.add_argument(f"--{which}-engine-commit", required=True)
    parser.add_argument("--titan-commit", required=True)
    parser.add_argument("--legacy-worker", type=Path, required=True, help="Incompatible pre-standalone worker")
    parser.add_argument("--legacy-worker-sha256", required=True)
    args = parser.parse_args()
    assert _hash(args.legacy_worker) == args.legacy_worker_sha256
    assert args.previous_engine_commit != args.candidate_engine_commit
    locks = [args.candidate_lock, args.previous_lock]
    pins = [args.candidate_lock_sha256, args.previous_lock_sha256]
    assert [_hash(lock) for lock in locks] == pins
    rows = [json.loads(lock.read_text(encoding="ascii")) for lock in locks]
    for row in rows:
        assert row["titan_commit"] == args.titan_commit
    assert rows[0]["worker_sha256"] != rows[1]["worker_sha256"]
    previous = JoinedEngine(lock=locks[1], lock_sha256=pins[1])
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        model = root / "Вес  joined.gguf"
        model.write_bytes(runpy.run_path(str(ROOT / "titan_native/tests/completion/process.py"))["fixture"]())
        assert _hash(model) == FIXTURE_SHA256

        # Use the installed candidate, reject bad updates, then explicitly
        # select the previous worker without reinstalling the same wheel.
        latest = _exercise(locks[0], pins[0], model, args.titan_commit, args.candidate_engine_commit, previous.worker)
        _reject(locks[0], "0" * 64, model, "join_lock_hash_mismatch", previous.worker)
        lock, pin = _kit(root / "wrong-wheel", {**rows[0], "titan_commit": "0" * 40}, latest.worker)
        _reject(lock, pin, model, "join_titan_source_mismatch", previous.worker)
        lock, pin = _kit(root / "swapped-worker", rows[0], previous.worker)
        _reject(lock, pin, model, "worker_hash_mismatch", previous.worker)
        lock, pin = _kit(
            root / "old-protocol", {**rows[0], "worker_sha256": args.legacy_worker_sha256}, args.legacy_worker
        )
        # v0.7.4 emits a fatal free-form reason containing ':', outside the
        # strict v2 reason grammar. It has not negotiated a stand-alone session.
        _reject(lock, pin, model, "invalid_frame", previous.worker)
        _exercise(locks[1], pins[1], model, args.titan_commit, args.previous_engine_commit, latest.worker)
        _exercise(locks[0], pins[0], model, args.titan_commit, args.candidate_engine_commit, previous.worker)
        assert _hash(model) == FIXTURE_SHA256
    assert [_hash(lock) for lock in locks] == pins
    assert [_hash(selection.worker) for selection in (latest, previous)] == [row["worker_sha256"] for row in rows]
    print(json.dumps({
        "result": "PASS",
        "api_and_cli": "candidate -> rejection -> explicit previous -> candidate, direct and staged",
        "titan_commit": args.titan_commit,
        "candidate_engine_commit": args.candidate_engine_commit,
        "previous_engine_commit": args.previous_engine_commit,
        "candidate_worker_sha256": latest.worker_sha256,
        "previous_worker_sha256": previous.worker_sha256,
        "legacy_worker_sha256": args.legacy_worker_sha256,
        "fixture_sha256": FIXTURE_SHA256,
        "lock_sha256": pins,
        "output": EXPECTED,
        "rejections_each_api_and_cli": 4,
        "version": version("nexus_simple"),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
