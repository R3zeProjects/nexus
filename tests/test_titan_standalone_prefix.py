"""S7 D2: private v3 prefix, strict route, transport substitution and rollback."""

from __future__ import annotations

import json
import runpy
from pathlib import Path

import pytest

from nexus_simple import _standalone_io as io
from nexus_simple import standalone as api

legacy = runpy.run_path(str(Path(__file__).parent / "test_titan_standalone_session.py"))
Route = legacy["Route"]
EMPTY = {"retained_tokens": 0, "retained_kv_bytes": 0}
PREFIX = {"retained_tokens": 3, "retained_kv_bytes": 48}
PROTOCOL = "titan-session/3"
BUDGET = 1 << 20
HEADER = dict(
    legacy["READY"],
    protocol=PROTOCOL,
    session_bytes=BUDGET,
    prefix_index_bytes=49200,
    cross_request_kv=True,
    **EMPTY,
)


def answer(number=1, completed=1, k=0, *, keep=True):
    return dict(
        legacy["success"](number, completed),
        protocol=PROTOCOL,
        path="kv_prefix" if k else "cold",
        reused_tokens=k,
        prompt_tokens_evaluated=3 - k,
        forwarded_tokens=3 - k,
        **(PREFIX if keep else EMPTY),
    )


def status(number=2, done=1, **columns):
    return dict(legacy["BASE"], event="status", id=number, completed=done, **PREFIX) | {
        "protocol": PROTOCOL,
        **columns,
    }


def start(monkeypatch, route, **opts):
    monkeypatch.setattr(io, "start", route.start)
    inputs = {"worker": "/explicit", "model": "/weights", "prefix_reuse": True, "session_bytes": BUDGET}
    return api.TitanSession(**(inputs | opts))


@pytest.mark.parametrize(
    ("name", "value"),
    (
        ("prefix_reuse", 1),
        ("prefix_reuse", "1"),
        ("prefix_reuse", None),
        ("prefix_reuse", False),
        ("session_bytes", 0),
        ("session_bytes", True),
        ("session_bytes", -1),
        ("session_bytes", 1048576.0),
        ("session_bytes", "1048576"),
        ("session_bytes", (1 << 30) + 1),
    ),
)
def test_reject_before_process(monkeypatch, name, value):
    route = Route(hello=HEADER)
    with pytest.raises(ValueError):
        start(monkeypatch, route, **{name: value})
    assert route.opened == []


@pytest.mark.parametrize(
    "changes",
    (
        {"protocol": "titan-session/2"},
        {"cross_request_kv": 1},
        {"cross_request_kv": False},
        {"prefix_index_bytes": BUDGET},
        {"prefix_index_bytes": 0},
        {"prefix_index_bytes": True},
        {"session_bytes": BUDGET + 1},
        {"retained_tokens": 1},
        {"retained_tokens": False},
        {"retained_kv_bytes": 1},
        {"history": True},
    ),
)
def test_no_downgrade_or_unknown_initial_state(monkeypatch, changes):
    route = Route(hello=HEADER | changes)
    with pytest.raises(api.TitanProtocolError):
        start(monkeypatch, route)
    assert route.stops == [False] and not route.calls and len(route.opened) == 1


def test_v2_unchanged_and_no_upgrade(monkeypatch):
    route = Route(hello=HEADER)
    with pytest.raises(api.TitanProtocolError):
        start(monkeypatch, route, prefix_reuse=False, session_bytes=None)
    assert len(route.opened) == 1 and not route.calls
    route = Route(legacy["success"](1))
    with start(monkeypatch, route, prefix_reuse=False, session_bytes=None) as client:
        with pytest.raises(ValueError):
            client.generate("X", prefix=api.PrefixPolicy())
        assert client.generate("X", max_tokens=1).prefix is None
        assert client.ready.protocol == "titan-session/2"
    assert len(route.calls) == 1 and "reuse" not in route.calls[0] and "reset" not in route.calls[0]


@pytest.mark.parametrize(
    "bad",
    (
        {"reused_tokens": True},
        {"reused_tokens": 1, "path": "kv_prefix", "forwarded_tokens": 2, "prompt_tokens_evaluated": 2},
        {"reused_tokens": 3, "path": "kv_prefix", "forwarded_tokens": 0, "prompt_tokens_evaluated": 0},
        {"path": "kv_prefix"},
        {"path": "answer_cache"},
        {"prompt_tokens_evaluated": True},
        {"prompt_tokens_evaluated": 1},
        {"forwarded_tokens": 1},
        {"forwarded_tokens": True},
        {"retained_tokens": 2},
        {"retained_kv_bytes": 64},
        {"retained_kv_bytes": False},
        {"kv_bytes": 47},
        {"kv_bytes": 51, "retained_kv_bytes": 51},
        {"workspace_bound_bytes": BUDGET - 48},
        {"session_bytes": BUDGET},
        {"extra": 0},
    ),
)
def test_invalid_work_retires_without_resend(monkeypatch, bad):
    route = Route(answer() | bad, hello=HEADER)
    with start(monkeypatch, route) as client:
        with pytest.raises(api.TitanProtocolError):
            client.generate("X", max_tokens=1)
        assert client.pid is None
        with pytest.raises(api.TitanProcessError):
            client.generate("X", max_tokens=1)
    assert len(route.calls) == len(route.opened) == 1 and route.stops == [False]


def test_stateful_boundary(monkeypatch):
    route = Route(
        answer(),
        status(),
        answer(3, 2, 2),
        answer(4, 3, keep=False),
        answer(5, 4),
        answer(6, 5),
        legacy["error"](7, "cancelled"),
        status(8, 5, **EMPTY),
        answer(9, 6),
        status(10, 0, event="reset", epoch=1, **EMPTY),
        hello=HEADER,
    )
    with start(monkeypatch, route) as client:
        assert client.ready.protocol == PROTOCOL
        assert client.ready.session_bytes == BUDGET and client.ready.prefix_index_bytes == 49200
        assert client.generate("X", max_tokens=1).prefix.path == "cold"
        assert client.status().retained_tokens == 3
        for bad in (1, False, "on", {"reuse": True}):
            with pytest.raises(ValueError):
                client.generate("X", max_tokens=1, prefix=bad)
        for key in ("reuse", "reset"):
            with pytest.raises(ValueError):
                api.PrefixPolicy(**{key: 1})
        reply = client.generate("X", max_tokens=1)
        assert reply.prefix.path == "kv_prefix" and reply.prefix.reused_tokens == 2
        assert reply.prefix.prompt_tokens_evaluated == reply.prefix.forwarded_tokens == 1
        assert reply.snapshot.retained_kv_bytes == 48
        policy = api.PrefixPolicy(reuse=False)
        assert client.generate("X", max_tokens=1, prefix=policy).snapshot.retained_tokens == 0
        assert route.calls[-1]["reuse"] is False
        assert client.generate("X", max_tokens=1).prefix.path == "cold"
        assert client.generate("X", max_tokens=1, prefix=api.PrefixPolicy(reset=True)).prefix.path == "cold"
        assert route.calls[-1]["reset"] is True
        with pytest.raises(api.TitanRequestError) as rejected:
            client.generate("X", max_tokens=1)
        assert rejected.value.code == "cancelled"
        assert client.status().retained_kv_bytes == 0
        assert client.generate("X", max_tokens=1).prefix.path == "cold"
        assert client.reset().retained_tokens == 0
        assert len(route.calls) == 10 and client.pid is not None


@pytest.mark.parametrize("issue", ("width", "over_previous", "reset", "reuse", "growth", "status", "lost"))
def test_consistency_across_requests(monkeypatch, issue):
    nxt = answer(2, 2, 2)
    if issue == "width":
        nxt.update(kv_bytes=96, retained_kv_bytes=96)
    if issue == "over_previous":
        nxt.update(
            input_tokens=6,
            kv_bytes=96,
            retained_tokens=6,
            retained_kv_bytes=96,
            reused_tokens=4,
            prompt_tokens_evaluated=2,
            forwarded_tokens=2,
        )
    if issue == "growth":
        nxt = status(retained_tokens=4, retained_kv_bytes=64)
    if issue == "status":
        nxt = status(retained_kv_bytes=47)
    if issue == "lost":
        nxt = status(**EMPTY)
    route = Route(answer(), nxt, hello=HEADER)
    with start(monkeypatch, route) as client:
        client.generate("X", max_tokens=1)
        with pytest.raises(api.TitanProtocolError):
            if nxt["event"] == "status":
                client.status()
            else:
                p = api.PrefixPolicy(reset=issue == "reset", reuse=issue != "reuse")
                client.generate("X", max_tokens=1, prefix=p)
        assert client.pid is None


def test_reject_wrong_ready_does_not_reopen(monkeypatch):
    route = Route(hello=json.loads(json.dumps(legacy["READY"])))
    with pytest.raises(api.TitanProtocolError):
        start(monkeypatch, route)
    assert len(route.opened) == 1 and not route.calls and route.stops == [False]
