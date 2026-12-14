"""S8 D2: private v4 snapshots. Test the wire through the public client."""

from __future__ import annotations

import runpy
from pathlib import Path

import pytest

from nexus_simple import standalone as api

s7 = runpy.run_path(str(Path(__file__).parent / "test_titan_standalone_prefix.py"))
Route = s7["Route"]
PROTOCOL = "titan-session/4"
EMPTY = {"snapshots": 0, "snapshot_bytes": 0, "latest_snapshot_tokens": 0}
ONE = {"snapshots": 1, "snapshot_bytes": 40, "latest_snapshot_tokens": 2}
READY = dict(
    s7["HEADER"],
    protocol=PROTOCOL,
    snapshot_codec="raw",
    checkpoint_decode=False,
    snapshot_index_bytes=2632,
    snapshot_budget_bytes=65536,
    slots=3,
    stride=2,
    **EMPTY,
)


def options():
    return api.CheckpointOptions(bytes=65536, slots=3, stride=2, decode=False)


def open_client(monkeypatch, route, **opts):
    settings = {"checkpoints": options()} | opts
    return s7["start"](monkeypatch, route, **settings)


def answer(n=1, hit=False):
    return (
        s7["answer"](n, n, 2 if hit else 0)
        | ONE
        | {
            "protocol": PROTOCOL,
            "captured": int(not hit),
            "skipped": 0,
            "path": "checkpoint" if hit else "cold",
        }
    )


def status(n=2, done=1):
    return s7["status"](n, done) | ONE | {"protocol": PROTOCOL}


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("bytes", -1),
        ("bytes", 0),
        ("bytes", True),
        ("bytes", 1.5),
        ("bytes", 1 << 31),
        ("slots", 0),
        ("slots", 65),
        ("slots", True),
        ("slots", "3"),
        ("slots", 2.0),
        ("stride", 0),
        ("stride", 262145),
        ("stride", True),
        ("stride", None),
        ("decode", 1),
        ("decode", 0),
        ("decode", "on"),
        ("decode", None),
    ],
)
def test_options(field, value):
    with pytest.raises(ValueError):
        api.CheckpointOptions(**{field: value})


def test_reject_locally(monkeypatch):
    route = Route(hello=READY)
    for value in (False, {}, 1, api.PrefixPolicy()):
        with pytest.raises(ValueError):
            open_client(monkeypatch, route, checkpoints=value)
    with pytest.raises(ValueError):
        open_client(monkeypatch, route, prefix_reuse=False, session_bytes=None)
    assert not route.opened
    with pytest.raises(ValueError):
        api.PrefixPolicy(restore_only=1)
    older = Route(hello=s7["HEADER"])
    with s7["start"](monkeypatch, older) as client:
        with pytest.raises(ValueError):
            client.generate("X", max_tokens=1, prefix=api.PrefixPolicy(restore_only=True))
        assert not older.calls


@pytest.mark.parametrize(
    "bad",
    [
        {"protocol": "titan-session/3"},
        {"snapshot_codec": "delta"},
        {"checkpoint_decode": 0},
        {"checkpoint_decode": True},
        {"snapshot_index_bytes": 0},
        {"snapshot_index_bytes": 65537},
        {"snapshot_budget_bytes": 65535},
        {"snapshot_budget_bytes": True},
        {"slots": 2},
        {"slots": 3.0},
        {"stride": True},
        {"stride": 1},
        {"snapshot_bytes": 1},
        {"snapshots": 1},
        {"latest_snapshot_tokens": True},
        {"history": True},
        {"reserved": 0},
    ],
)
def test_wrong_ready(monkeypatch, bad):
    route = Route(hello=READY | bad)
    with pytest.raises(api.TitanProtocolError):
        open_client(monkeypatch, route)
    assert len(route.opened) == 1 and not route.calls and route.stops == [False]


@pytest.mark.parametrize(
    "bad",
    [
        {"snapshot_bytes": 41},
        {"snapshot_bytes": 80},
        {"snapshot_bytes": 20},
        {"snapshot_bytes": 40.0},
        {"snapshot_bytes": 0},
        {"snapshot_bytes": 65536},
        {"snapshots": True},
        {"snapshots": 4},
        {"snapshots": 0},
        {"snapshots": 2},
        {"latest_snapshot_tokens": 4},
        {"latest_snapshot_tokens": 1},
        {"latest_snapshot_tokens": 0},
        {"latest_snapshot_tokens": 2.0},
        {"captured": 0},
        {"captured": True},
        {"captured": 2},
        {"skipped": 1},
        {"skipped": False},
        {"path": "checkpoint"},
        {"captured": 0, "skipped": 1},
        {"extra": False},
    ],
)
def test_invalid_journal_retired(monkeypatch, bad):
    route = Route(answer() | bad, hello=READY)
    with open_client(monkeypatch, route) as client:
        with pytest.raises(api.TitanProtocolError):
            client.generate("X", max_tokens=1)
        assert client.pid is None
    assert len(route.calls) == 1 and route.stops == [False]


@pytest.mark.parametrize("issue", ["status", "reset", "live", "unaligned", "disabled", "lost", "count"])
def test_inconsistent_observations(monkeypatch, issue):
    bad = answer(2, True)
    if issue == "status":
        bad = status() | EMPTY
    elif issue == "reset":
        bad = status(2, 0) | {"event": "reset", "epoch": 1} | s7["EMPTY"]
    elif issue == "live":
        bad["path"] = "kv_prefix"
    elif issue == "unaligned":
        bad.update(reused_tokens=1, prompt_tokens_evaluated=2, forwarded_tokens=2, captured=1)
    elif issue == "lost":
        bad.update(EMPTY)
    elif issue == "count":
        del bad["captured"]
    route = Route(answer(), bad, hello=READY)
    with open_client(monkeypatch, route) as client:
        client.generate("X", max_tokens=1)
        with pytest.raises(api.TitanProtocolError):
            if issue in ("status", "reset"):
                getattr(client, issue)()
            else:
                flags = api.PrefixPolicy(restore_only=True, reuse=issue != "disabled")
                client.generate("X", max_tokens=1, prefix=flags)
        assert client.pid is None


def test_recovery(monkeypatch):
    route = Route(
        answer(),
        answer(2, True),
        status(3, 2),
        s7["legacy"]["error"](4, "cancelled"),
        status(5, 2) | EMPTY | s7["EMPTY"],
        answer(3) | {"id": 6},
        status(7, 0) | {"event": "reset", "epoch": 1} | EMPTY | s7["EMPTY"],
        hello=READY,
    )
    flags = api.PrefixPolicy(restore_only=True)
    with open_client(monkeypatch, route) as client:
        assert client.ready.protocol == PROTOCOL and client.ready.checkpoints == options()
        assert client.ready.initial.checkpoints == api.CheckpointState()
        first = client.generate("X", max_tokens=1)
        assert first.prefix.captured == 1 and not first.prefix.skipped
        reply = client.generate("X", max_tokens=1, prefix=flags)
        assert reply.prefix.path == "checkpoint" and reply.prefix.reused_tokens == 2
        assert client.status().checkpoints == api.CheckpointState(1, 40, 2)
        with pytest.raises(api.TitanRequestError):
            client.generate("X", max_tokens=1, prefix=flags)
        assert client.status().checkpoints == api.CheckpointState()
        assert client.generate("X", max_tokens=1, prefix=flags).prefix.path == "cold"
        assert client.reset().checkpoints == api.CheckpointState()
    assert len(route.opened) == 1 and route.stops == [True]
    assert route.calls[1]["restore_only"] is True
