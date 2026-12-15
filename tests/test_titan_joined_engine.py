"""Lock, wheel marker and CLI checks without downloading or running a model."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from nexus_simple import joined_engine, nexus_cli
from nexus_simple.joined_engine import JoinedEngine, TitanJoinError
from scripts import build_titan_join

TITAN = "a" * 40
ENGINE = "b" * 40
WORKER = "c" * 64
LOCK = {"schema": 1, "titan_commit": TITAN, "engine_commit": ENGINE, "worker_sha256": WORKER}


def lock_file(tmp_path, row=LOCK):
    path = tmp_path / "join-lock.json"
    payload = row if type(row) is bytes else json.dumps(row).encode()
    path.write_bytes(payload)
    return path, hashlib.sha256(payload).hexdigest()


def test_selects_exact_worker_without_launching(tmp_path, monkeypatch):
    path, sha = lock_file(tmp_path)
    monkeypatch.setattr(joined_engine, "_source_id", lambda: TITAN + "\n")
    calls = []

    def launch(**kwargs):
        calls.append(kwargs)
        return "session"

    monkeypatch.setattr(joined_engine, "TitanSession", launch)
    engine = JoinedEngine(lock=path, lock_sha256=sha)
    worker = tmp_path / "worker/bin/nexus-titan"
    assert (engine.titan_commit, engine.engine_commit, engine.worker_sha256) == (TITAN, ENGINE, WORKER)
    assert engine.worker == worker and not calls
    weights = tmp_path / "model.gguf"
    assert engine.open(model=weights, profile="staged", startup_timeout_ms=90) == "session"
    assert calls == [
        dict(worker=worker, sha256=WORKER, model=weights, profile="staged",
             startup_timeout_ms=90, transport_timeout_ms=30000)
    ]


@pytest.mark.parametrize("bad_pin", ["", "0" * 63, "A" * 64, None])
def test_bad_trusted_pin_is_rejected_before_io(tmp_path, bad_pin):
    with pytest.raises(TitanJoinError, match="^join_lock_pin_invalid$"):
        JoinedEngine(lock=tmp_path / "missing", lock_sha256=bad_pin)


def test_wrong_lock_hash_and_source_are_distinct(tmp_path, monkeypatch, capsys):
    path, sha = lock_file(tmp_path)
    monkeypatch.setattr(joined_engine, "_source_id", lambda: ENGINE + "\n")
    with pytest.raises(TitanJoinError, match="^join_titan_source_mismatch$"):
        JoinedEngine(lock=path, lock_sha256=sha)
    with pytest.raises(TitanJoinError, match="^join_lock_hash_mismatch$"):
        JoinedEngine(lock=path, lock_sha256="0" * 64)
    argv = ["joined", "--lock", str(path), "--lock-sha256", sha, "--model", "NOT_READ", "prompt"]
    assert nexus_cli.main(argv) == 1
    out = capsys.readouterr()
    assert not out.out and out.err == "nexus joined: join_titan_source_mismatch\n"


@pytest.mark.parametrize(
    "bad_lock",
    [
        {},
        [],
        {**LOCK, "schema": True},
        {**LOCK, "schema": 2},
        {**LOCK, "schema": 1.0},
        {**LOCK, "engine_commit": "engine"},
        {**LOCK, "titan_commit": ENGINE.upper()},
        {**LOCK, "worker_sha256": 4},
        {**LOCK, "worker": "/tmp/not-selected"},
        json.dumps(LOCK).replace('"schema": 1', '"schema": 2, "schema": 1').encode(),
        b"\xff",
        b" " * 4097,
        b"[" * 1500 + b"]" * 1500,
    ],
)
def test_malformed_but_correctly_hashed_lock_rejected(tmp_path, bad_lock):
    path, sha = lock_file(tmp_path, bad_lock)
    with pytest.raises(TitanJoinError, match="^join_lock_invalid$"):
        JoinedEngine(lock=path, lock_sha256=sha)


def test_plain_wheel_does_not_claim_source_provenance(tmp_path):
    path, sha = lock_file(tmp_path)
    with pytest.raises(TitanJoinError, match="^join_wheel_unstamped$"):
        JoinedEngine(lock=path, lock_sha256=sha)


def test_source_marker_is_read_each_time_without_caching(tmp_path, monkeypatch):
    stamp = tmp_path / "_joined_source.txt"
    monkeypatch.setattr(joined_engine, "_SOURCE", stamp)
    lock, sha = lock_file(tmp_path)
    stamp.write_text(TITAN + "\n", encoding="ascii")
    assert JoinedEngine(lock=lock, lock_sha256=sha).titan_commit == TITAN
    stamp.write_text(ENGINE + "\n", encoding="ascii")
    with pytest.raises(TitanJoinError, match="^join_titan_source_mismatch$"):
        JoinedEngine(lock=lock, lock_sha256=sha)


def test_missing_or_nonregular_lock(tmp_path):
    for path in (tmp_path, tmp_path / "missing"):
        with pytest.raises(TitanJoinError, match="^join_lock_unavailable$"):
            JoinedEngine(lock=path, lock_sha256="b" * 64)


@pytest.mark.parametrize("close_fails", [False, True])
def test_joined_cli_only_emits_after_successful_close(tmp_path, monkeypatch, capsys, close_fails):
    path, sha = lock_file(tmp_path)
    monkeypatch.setattr(joined_engine, "_source_id", lambda: TITAN + "\n")

    class Client:
        worker_sha256 = WORKER
        ready = SimpleNamespace(profile="staged", protocol="titan-session/2")

        def __enter__(self):
            return self

        def __exit__(self, *_):
            if close_fails:
                raise TitanJoinError("cleanup_failed")

        def generate(self, prompt, *, max_tokens, timeout_ms):
            assert (prompt, max_tokens, timeout_ms) == ("X", 3, 5000)
            return SimpleNamespace(output="é", token_ids=(198, 172), finish_reason="length")

    def launch(**kwargs):
        assert kwargs["worker"] == tmp_path / "worker/bin/nexus-titan"
        assert kwargs["sha256"] == WORKER and kwargs["profile"] == "staged"
        assert Path(kwargs["model"]).is_absolute()
        return Client()

    def legacy(*args):
        pytest.fail("explicit join must not fall back to the legacy loader")

    monkeypatch.setattr(joined_engine, "TitanSession", launch)
    monkeypatch.setattr(nexus_cli, "_find_engine_binary", legacy)
    argv = ["joined", "--lock", str(path), "--lock-sha256", sha, "--model", "model.gguf",
            "--profile", "staged", "--max-tokens", "3", "--timeout-ms", "5000", "--json", "X"]
    assert nexus_cli.main(argv) == int(close_fails)
    out = capsys.readouterr()
    if close_fails:
        assert not out.out and out.err == "nexus joined: cleanup_failed\n"
    else:
        row = json.loads(out.out)
        assert not out.err
        assert row["titan_commit"] == TITAN and row["engine_commit"] == ENGINE
        assert row["worker_sha256"] == WORKER and row["output"] == "é" and row["token_ids"] == [198, 172]


def test_builder_guard_does_not_touch_existing_kit(tmp_path, monkeypatch):
    marker = tmp_path / "join-lock.json"
    marker.write_bytes(b"previous")
    monkeypatch.setattr(build_titan_join, "_git", lambda _, command, flag, rev: rev[:40])
    monkeypatch.setattr(build_titan_join.sys, "platform", "linux")
    monkeypatch.setattr(build_titan_join.platform, "machine", lambda: "x86_64")
    with pytest.raises(FileExistsError, match="kit output already exists"):
        build_titan_join.build(tmp_path, TITAN, ENGINE, tmp_path, 1)
    assert marker.read_bytes() == b"previous"


@pytest.mark.parametrize("unlocked", ["engine", "0" * 7, "A" * 40, TITAN + "^"])
def test_builder_refuses_moving_or_partial_refs(tmp_path, unlocked):
    with pytest.raises(ValueError, match="full lowercase Git commit"):
        build_titan_join._pin(tmp_path, unlocked)
