"""S10: declarations, publication rules, denied cache hits and client recovery."""

from __future__ import annotations

import runpy
from pathlib import Path

import pytest

from nexus_simple import standalone as api

delta = runpy.run_path(str(Path(__file__).parent / "test_titan_standalone_delta.py"))
raw = delta["raw"]
s7 = raw["s7"]
Route = raw["Route"]
legacy = s7["legacy"]
PROTOCOL = "titan-session/6"
EMPTY = {"answer_count": 0, "answer_bytes": 0, "answer_capacity_bytes": 0}
ONE = {"answer_count": 1, "answer_bytes": 17, "answer_capacity_bytes": 17}
READY = dict(
    delta["READY"],
    protocol=PROTOCOL,
    answer_budget_bytes=8192,
    answer_index_bytes=4464,
    answer_ttl_ms=0,
    **EMPTY,
)


def start(monkeypatch, route, **options):
    settings = {
        "answers": api.AnswerOptions(bytes=8192),
        "checkpoints": api.CheckpointOptions(codec="delta", bytes=65536, stride=2),
        "sha256": legacy["PIN"],
    } | options
    return s7["start"](monkeypatch, route, **settings)


def stored(n=1):
    return dict(
        delta["answer"](),
        id=n,
        completed=n,
        protocol=PROTOCOL,
        answer_state="stored",
        generator_calls=1,
        **ONE,
    )


def replay(n=2):
    return dict(
        stored(n),
        answer_state="hit",
        path="answer_cache",
        generator_calls=0,
        generation=False,
        captured=0,
        generated_tokens=0,
        prompt_tokens_evaluated=0,
        forwarded_tokens=0,
        kv_bytes=0,
        workspace_bound_bytes=0,
    )


@pytest.mark.parametrize(
    "options",
    [
        {"bytes": 0},
        {"bytes": True},
        {"bytes": 1 << 31},
        {"bytes": 1.5},
        {"bytes": -1},
        {"bytes": "42"},
        {"ttl_ms": False},
        {"ttl_ms": 0},
        {"ttl_ms": 86400001},
        {"ttl_ms": -1},
        {"ttl_ms": "1"},
    ],
)
def test_invalid_limits(options):
    with pytest.raises(ValueError):
        api.AnswerOptions(**({"bytes": 8192} | options))


@pytest.mark.parametrize("ns", [None, 1, False, {}, [], b"", "a\0b", "x" * 257, "я" * 129, "\ud800"])
def test_invalid_namespace(ns):
    with pytest.raises(ValueError):
        api.AnswerPolicy(namespace=ns)


def test_explicit_only(monkeypatch):
    route = Route(hello=READY)
    for options in ({"answers": 1}, {"prefix_reuse": False, "session_bytes": None, "checkpoints": None}):
        with pytest.raises(ValueError):
            start(monkeypatch, route, **options)
    assert not route.opened
    old = Route(hello=delta["READY"])
    with delta["client"](monkeypatch, old) as client, pytest.raises(ValueError):
        client.generate("X", answers=api.AnswerPolicy())
    assert not old.calls
    with pytest.raises(ValueError):
        api.AnswerPolicy(cache=1)
    name = "secret" * 30
    assert name not in repr(api.AnswerPolicy(namespace=name))


@pytest.mark.parametrize(
    "bad",
    [
        {"protocol": "titan-session/5"},
        {"answer_ttl_ms": True},
        {"answer_ttl_ms": 9},
        {"answer_index_bytes": 0},
        {"answer_index_bytes": 8193},
        {"answer_budget_bytes": 8193},
        {"answer_count": 1},
        {"answer_bytes": 1},
        {"answer_capacity_bytes": 1},
        {"snapshot_codec": "raw"},
        {"namespace": "n"},
    ],
)
def test_downgrade(monkeypatch, bad):
    route = Route(hello=READY | bad)
    with pytest.raises(api.TitanProtocolError):
        start(monkeypatch, route)
    assert not route.calls and route.stops == [False]


@pytest.mark.parametrize(
    "bad",
    [
        {"protocol": "titan-session/5"},
        {"generation": True},
        {"generator_calls": 1},
        {"generator_calls": False},
        {"prompt_tokens_evaluated": 1},
        {"reused_tokens": 1},
        {"forwarded_tokens": 1},
        {"generated_tokens": 1},
        {"generated_tokens": False},
        {"answer_state": "stored"},
        {"path": "cold"},
        {"answer_state": "lost"},
        {"output": "x" * 257},
        {"token_ids": [999]},
        {"token_ids": []},
        {"finish_reason": "stop"},
        {"retained_tokens": 0},
        {"retained_kv_bytes": 64},
        {"snapshots": 0},
        {"captured": 1},
        {"skipped": True},
        {"answer_count": 0},
        {"answer_count": 2},
        {"answer_bytes": 8},
        {"answer_capacity_bytes": 18},
        {"kv_bytes": 1},
        {"workspace_bound_bytes": 1},
        {"live_payload_bytes": 1},
        {"unexpected": 0},
    ],
)
def test_refuse_inconsistent_replay(monkeypatch, bad):
    route = Route(stored(), replay() | bad, hello=READY)
    parts = []
    with start(monkeypatch, route) as client:
        client.generate("X", max_tokens=1)
        with pytest.raises(api.TitanProtocolError):
            client.generate("X", max_tokens=1, on_bytes=parts.append)
    assert not parts and route.stops == [False] and len(route.calls) == 2


@pytest.mark.parametrize(
    "bad",
    [
        {"answer_count": 0},
        {"answer_count": True},
        {"answer_count": 129},
        {"answer_count": 2},
        {"answer_bytes": 16},
        {"answer_bytes": 18},
        {"answer_capacity_bytes": 10},
        {"answer_capacity_bytes": 9999},
        {"generator_calls": False},
        {"answer_state": "hit"},
        {"answer_state": "empty"},
        {"answer_state": "no_space"},
        {"answer_state": "bypassed"},
        {"answer_state": "unknown"},
        {"path": "answer_cache"},
    ],
)
def test_bad_commit(monkeypatch, bad):
    route = Route(stored() | bad, hello=READY)
    with start(monkeypatch, route) as x, pytest.raises(api.TitanProtocolError):
        x.generate("X", max_tokens=1)
    assert route.stops == [False]


@pytest.mark.parametrize(
    "options",
    [
        {"prefix": api.PrefixPolicy(reset=True)},
        {"prefix": api.PrefixPolicy(reuse=False)},
        {"answers": api.AnswerPolicy(namespace="other")},
        {"answers": api.AnswerPolicy(cache=False)},
    ],
)
def test_bypass_never_hits(monkeypatch, options):
    route = Route(stored(), replay(), hello=READY)
    with start(monkeypatch, route) as x:
        x.generate("X", max_tokens=1)
        with pytest.raises(api.TitanProtocolError):
            x.generate("X", max_tokens=1, **options)
    assert len(route.calls) == 2 and route.stops == [False]


def test_no_prior(monkeypatch):
    route = Route(replay(1), hello=READY)
    with start(monkeypatch, route) as x, pytest.raises(api.TitanProtocolError):
        x.generate("X", max_tokens=1)
    assert len(route.calls) == 1 and route.stops == [False]


def test_reject_delta_before_hit(monkeypatch):
    route = Route(stored(), legacy["delta"](2), replay(), hello=READY)
    parts = []
    with start(monkeypatch, route) as x:
        x.generate("X", max_tokens=1)
        with pytest.raises(api.TitanProtocolError):
            x.generate("X", max_tokens=1, on_bytes=parts.append)
    assert parts == [b"A"] and route.stops == [False]


def test_publication(monkeypatch):
    route = Route(stored(), replay(), replay(3), replay(4), hello=READY)
    parts = []
    policy = api.AnswerPolicy(namespace="Я" * 128)
    with start(monkeypatch, route) as x:
        a = x.generate("X", max_tokens=1, answers=policy)
        assert a.generated_tokens == 1 and a.answer_state == "stored" and a.generator_calls == 1
        assert a.snapshot.answers == api.AnswerState(1, 17, 17)

        def callback(part):
            parts.append(part)
            with pytest.raises(api.TitanBusy):
                x.status()
            assert not x.cancel()

        b = x.generate("X", max_tokens=1, answers=policy, on_bytes=callback)
        assert b.output == "A" and b.token_ids == (260,) and b.generated_tokens == b.generator_calls == 0
        assert parts == [b"A"] and b.answer_state == "hit" and b.prefix.path == "answer_cache"

        def fail(_):
            raise RuntimeError("consumer")

        with pytest.raises(RuntimeError, match="consumer"):
            x.generate("X", max_tokens=1, answers=policy, on_bytes=fail)
        assert x.generate("X", max_tokens=1, answers=policy).answer_state == "hit"
    assert route.stops == [True] and not route.signals and len(route.calls) == 4
    assert all(q["cache"] is True and q["namespace"] == policy.namespace for q in route.calls)


@pytest.mark.parametrize("reason", ["cancelled", "deadline", "invalid_request"])
def test_recover(monkeypatch, reason):
    st = dict(
        raw["status"](3), protocol=PROTOCOL, retained_tokens=0, retained_kv_bytes=0, **raw["EMPTY"], **EMPTY
    )
    route = Route(stored(), legacy["error"](2, reason), st, dict(stored(4), completed=2), hello=READY)
    with start(monkeypatch, route) as x:
        x.generate("X", max_tokens=1)
        with pytest.raises(api.TitanRequestError):
            x.generate("X", max_tokens=1)
        assert x.status().answers == api.AnswerState()
        assert x.generate("X", max_tokens=1).answer_state == "stored"
    assert [q["id"] for q in route.calls] == [1, 2, 3, 4]
