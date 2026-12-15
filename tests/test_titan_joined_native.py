"""Opt-in native route and model pin unit tests. No network, weights or worker required."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from nexus_simple import joined_engine, joined_native, nexus_cli
from nexus_simple.joined_native import JoinedNative, JoinedNativeError, JoinedNativeResult
from scripts import build_titan_join as builder

TITAN = "a" * 40
WORKER = "b" * 64
COMMAND = ["native", "--model", "model.gguf", "user"]
FLAGS = [
    "--joined-lock", "source/join-lock.json",
    "--joined-lock-sha256", "c" * 64,
    "--joined-model-sha256", "d" * 64,
]


def fail(*args, **kwargs):
    pytest.fail("unexpected worker/configuration path")


def fixture(tmp_path, monkeypatch, *, engine=joined_native._S26_ENGINE):
    lock = tmp_path / "join-lock.json"
    payload = json.dumps({
        "schema": 1, "titan_commit": TITAN, "engine_commit": engine, "worker_sha256": WORKER,
    }).encode()
    lock.write_bytes(payload)
    marker = tmp_path / "source.txt"
    marker.write_text(TITAN + "\n", encoding="ascii")
    monkeypatch.setattr(joined_engine, "_SOURCE", marker)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"synthetic fixture")
    return JoinedNative(
        lock=lock, lock_sha256=hashlib.sha256(payload).hexdigest(),
        model=model, model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
    )


@pytest.mark.parametrize("engine,projection_workers", [
    (builder.S26_ENGINE_COMMIT, 1),
    (builder.S26_PARALLEL_ENGINE_COMMIT, 1),
    (builder.S26_PARALLEL_ENGINE_COMMIT, 2),
])
def test_trusts_exact_forwarded_worker_and_model(tmp_path, monkeypatch, engine, projection_workers):
    cfg = replace(fixture(tmp_path, monkeypatch, engine=engine), projection_workers=projection_workers)
    received = {}

    class Client:
        def __init__(self, **kw):
            received.update(kw)

        def chat(self, prompt, **kw):
            assert (prompt, kw) == ("X", {"system": "Guide", "max_tokens": 2})
            return SimpleNamespace(
                output="AA", token_ids=(65, 65), finish_reason="length", prefill=19,
                window_bytes=received["window_bytes"], worker_sha256=WORKER,
            )

    def client(selected):
        assert selected == engine
        return Client, RuntimeError

    monkeypatch.setattr(joined_native, "_client", client)
    result = cfg.generate("X", system="Guide", max_tokens=2)
    assert received["model"] == cfg.model
    if projection_workers == 2:
        assert received["projection_workers"] == 2
    else:
        assert "projection_workers" not in received
    assert received["worker"] == tmp_path / "worker/bin/nexus-titan"
    assert received["sha256"] == WORKER and 0 < received["timeout_ms"] <= cfg.timeout_ms
    assert result == JoinedNativeResult(
        "AA", (65, 65), "length", 19, 1 << 20, "titan-qwen2-chat/1",
        TITAN, engine, str(received["worker"]), WORKER, cfg.model_sha256,
    )


def test_refuses_bad_model_before_worker(tmp_path, monkeypatch):
    cfg = replace(fixture(tmp_path, monkeypatch), model_sha256="a" * 64)
    monkeypatch.setattr(joined_native, "_client", lambda _: (fail, RuntimeError))
    with pytest.raises(JoinedNativeError, match="^native_model_hash_mismatch$"):
        cfg.generate("user", max_tokens=1)
    cfg.model.unlink()
    with pytest.raises(JoinedNativeError, match="^native_model_unavailable$"):
        cfg.generate("user", max_tokens=1)


def test_refuses_model_change_before_publishing_result(tmp_path, monkeypatch):
    cfg = fixture(tmp_path, monkeypatch)

    class Client:
        def __init__(self, *, model, **kwargs):
            self.model = model

        def chat(self, *args, **kwargs):
            self.model.write_bytes(b"changed")
            return SimpleNamespace()

    monkeypatch.setattr(joined_native, "_client", lambda _: (Client, RuntimeError))
    with pytest.raises(JoinedNativeError, match="^native_model_changed$"):
        cfg.generate("user", max_tokens=1)


@pytest.mark.parametrize(
    "kwargs", [
        {"model_sha256": "a" * 63}, {"timeout_ms": 0}, {"window_bytes": 65 << 20}, {"work_bytes": True},
        *({"projection_workers": bad} for bad in (0, 3, True, 2.0, "2", None)),
    ],
)
def test_refuses_invalid_budget_or_pin(tmp_path, monkeypatch, kwargs):
    cfg = fixture(tmp_path, monkeypatch)
    with pytest.raises((JoinedNativeError, ValueError)):
        replace(cfg, **kwargs)


def test_refuses_old_engine_and_wrong_or_missing_client(tmp_path, monkeypatch):
    cfg = fixture(tmp_path, monkeypatch, engine="a" * 40)
    with pytest.raises(JoinedNativeError, match="^native_s26_engine_unsupported$"):
        cfg.generate("user", max_tokens=1)
    cfg = fixture(tmp_path, monkeypatch)
    stamp = tmp_path / "engine-source.txt"
    monkeypatch.setattr(joined_native, "_S26_SOURCE", stamp)
    with pytest.raises(JoinedNativeError, match="^native_s26_wheel_unstamped$"):
        cfg.generate("user", max_tokens=1)
    stamp.write_text("0" * 40 + "\n", encoding="ascii")
    with pytest.raises(JoinedNativeError, match="^native_s26_source_mismatch$"):
        cfg.generate("user", max_tokens=1)


def test_parallel_pins_remain_narrow_and_refuse_mixed_profiles(tmp_path, monkeypatch):
    assert builder.S26_ENGINE_COMMITS == (joined_native._S26_ENGINE, joined_native._S26_PARALLEL_ENGINE)
    stamp = tmp_path / "engine-source.txt"
    monkeypatch.setattr(joined_native, "_S26_SOURCE", stamp)
    for wheel, lock in (builder.S26_ENGINE_COMMITS, builder.S26_ENGINE_COMMITS[::-1]):
        stamp.write_text(wheel + "\n", encoding="ascii")
        with pytest.raises(JoinedNativeError, match="^native_s26_source_mismatch$"):
            joined_native._client(lock)


def test_refuses_parallel_for_old_profile_before_model_or_worker(tmp_path, monkeypatch):
    cfg = replace(fixture(tmp_path, monkeypatch), projection_workers=2)
    monkeypatch.setattr(joined_native, "_client", lambda engine: (fail, RuntimeError))
    monkeypatch.setattr(joined_native, "_verified_model", fail)
    with pytest.raises(JoinedNativeError, match="^native_s26_projection_unsupported$"):
        cfg.generate("user", max_tokens=1)


def test_official_worker_error_preserves_code_without_retry(tmp_path, monkeypatch):
    class WireError(RuntimeError):
        code = "unsupported_qwen2_chat"

    cfg = fixture(tmp_path, monkeypatch)
    calls = []

    class Client:
        def __init__(self, **kw):
            calls.append(kw)

        def chat(self, *args, **kw):
            raise WireError()

    monkeypatch.setattr(joined_native, "_client", lambda _: (Client, WireError))
    with pytest.raises(JoinedNativeError, match="^unsupported_qwen2_chat$"):
        cfg.generate("user", max_tokens=1)
    assert len(calls) == 1


@pytest.mark.parametrize("extra", [[], ["--engine", "legacy"], ["--win", "0"]])
def test_unconfigured_native_still_uses_only_legacy(monkeypatch, extra):
    captured = []
    monkeypatch.setattr(nexus_cli, "_cmd_native_chat", lambda args: captured.append(args) or 0)
    monkeypatch.setattr(nexus_cli, "_cmd_native_joined", fail)
    assert nexus_cli.main(COMMAND + extra) == 0
    (args,) = captured
    assert args.engine == ("legacy" if "--engine" in extra else None)
    assert args.max_tokens == 256
    assert args.window_mib == (0 if "--win" in extra else 1536)


@pytest.mark.parametrize(
    "flags,reason",
    [
        (["--joined-json"], "--joined-lock requires"),
        (["--joined-projection-workers", "1"], "--joined-lock requires"),
        (["--joined-projection-workers", "2"], "--joined-lock requires"),
        (FLAGS[:2], "--joined-lock requires"),
        (FLAGS + ["--engine", "some-binary"], "legacy-only"),
        (FLAGS + ["--window-mib", "1536"], "legacy-only"),
        (FLAGS + ["--win=0"], "legacy-only"),
    ],
)
def test_bad_flags_are_rejected_before_selected_or_legacy_launch(monkeypatch, capsys, flags, reason):
    monkeypatch.setattr(joined_native, "JoinedNative", fail)
    monkeypatch.setattr(nexus_cli, "_cmd_native_chat", fail)
    assert nexus_cli.main(COMMAND + flags) == 1
    out = capsys.readouterr()
    assert not out.out and reason in out.err


def test_cli_rejects_bad_projection_workers_before_either_route(monkeypatch, capsys):
    monkeypatch.setattr(nexus_cli, "_cmd_native_chat", fail)
    monkeypatch.setattr(nexus_cli, "_cmd_native_joined", fail)
    with pytest.raises(SystemExit) as exc:
        nexus_cli.main(COMMAND + FLAGS + ["--joined-projection-workers", "3"])
    assert exc.value.code == 2
    out = capsys.readouterr()
    assert not out.out and "invalid choice" in out.err


@pytest.mark.parametrize("worker_result", ["AA", " ", None])
@pytest.mark.parametrize("workers", [None, 1, 2])
def test_joined_cli_only_emits_a_complete_answer(monkeypatch, capsys, worker_result, workers):
    seen = []

    class Client:
        def __init__(self, **kw):
            seen.append(kw)

        def generate(self, prompt, **kw):
            assert prompt == "user" and kw == {"system": "Guide", "max_tokens": 2}
            if worker_result is None:
                raise JoinedNativeError("worker_hash_mismatch")
            return JoinedNativeResult(
                worker_result, (65, 65), "length", 19, 2 << 20, "titan-qwen2-chat/1",
                TITAN, builder.S26_ENGINE_COMMIT, "/pin/nexus-titan", WORKER, "d" * 64,
            )

    monkeypatch.setattr(joined_native, "JoinedNative", Client)
    monkeypatch.setattr(nexus_cli, "_cmd_native_chat", fail)
    extra = [] if workers is None else ["--joined-projection-workers", str(workers)]
    code = nexus_cli.main(COMMAND + FLAGS + [
        "--max-tokens", "2", "--joined-system", "Guide", "--joined-window-mib", "2",
        "--joined-timeout-ms", "50", "--joined-json", *extra,
    ])
    expected_kwargs = {} if workers is None else {"projection_workers": workers}
    assert seen == [
        dict(lock=Path("source/join-lock.json"), lock_sha256="c" * 64, model="model.gguf",
             model_sha256="d" * 64, window_bytes=2 << 20, timeout_ms=50, **expected_kwargs)
    ]
    reply = capsys.readouterr()
    if worker_result == "AA":
        assert code == 0 and not reply.err
        row = json.loads(reply.out)
        assert row["output"] == "AA" and row["token_ids"] == [65, 65] and row["worker_sha256"] == WORKER
    else:
        expected = "worker_hash_mismatch" if worker_result is None else "no text returned"
        assert code == 1 and not reply.out and expected in reply.err


@pytest.mark.parametrize("engine_commit", builder.S26_ENGINE_COMMITS)
def test_builder_copies_only_unchanged_reviewed_client_closure(tmp_path, engine_commit):
    titan, engine = tmp_path / "titan", tmp_path / "engine"
    for r in (titan, engine):
        (r / "nexus_simple").mkdir(parents=True)
    for n in builder._S26_SOURCES:
        (engine / "nexus_simple" / n).write_bytes(n.encode())
    (engine / "nexus_simple" / "not_in_closure.py").write_bytes(b"excluded")
    builder._stage_native_s26(titan, engine, engine_commit)
    package = titan / "nexus_simple/_joined_s26"
    assert sorted(x.name for x in package.iterdir()) == sorted(
        (*builder._S26_SOURCES, "__init__.py", "_engine_source.txt")
    )
    for n in builder._S26_SOURCES:
        assert (package / n).read_bytes() == (engine / "nexus_simple" / n).read_bytes()
    assert (package / joined_native._S26_SOURCE.name).read_text() == engine_commit + "\n"


def test_builder_rejects_another_engine_before_writes(tmp_path, monkeypatch):
    monkeypatch.setattr(builder, "_pin", lambda _, pin: pin)
    monkeypatch.setattr(builder.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(builder.sys, "platform", "linux")
    out = tmp_path / "must-not-exist"
    with pytest.raises(ValueError, match="requires the accepted 0.8.54 or 0.8.57 engine commit"):
        builder.build(tmp_path, TITAN, "0" * 40, out, 1, native_s26=True)
    assert not out.exists()
