"""S9 D2. Validate compact checkpoints, audit integrity and fail-closed routing."""

from __future__ import annotations

import runpy
from pathlib import Path

import pytest

from nexus_simple import standalone as api

raw = runpy.run_path(str(Path(__file__).parent / "test_titan_standalone_checkpoints.py"))
Route = raw["Route"]
PROTOCOL = "titan-session/5"
READY = dict(raw["READY"], protocol=PROTOCOL, snapshot_codec="delta", snapshot_index_bytes=1616)


def client(monkeypatch, route):
    settings = api.CheckpointOptions(codec="delta", bytes=65536, stride=2)
    return raw["open_client"](monkeypatch, route, checkpoints=settings)


def answer():
    return dict(raw["answer"](), protocol=PROTOCOL, snapshot_bytes=800)


def report(**updates):
    return (
        dict(
            raw["status"](),
            protocol=PROTOCOL,
            snapshot_bytes=800,
            event="audit",
            verified=1,
            verified_bytes=40,
            snapshot_full_raw_bytes=40,
            snapshot_latest_bytes=40,
            snapshot_older_tail_bytes=0,
            snapshot_last_logical_increment=0,
            scratch_bytes=0,
            elapsed_ms=0,
        )
        | updates
    )


@pytest.mark.parametrize("value", [None, 1, True, "Delta", "auto", "none", b"delta", {}, []])
def test_bad_codec(value):
    with pytest.raises(ValueError):
        api.CheckpointOptions(codec=value)


def test_old_choice_and_timeout(monkeypatch):
    route = Route(hello=raw["READY"])
    with raw["open_client"](monkeypatch, route) as x:
        assert x.ready.checkpoints.codec == "raw"
        with pytest.raises(ValueError):
            x.audit_snapshots()
        assert not route.calls
    route = Route(answer(), report(), hello=READY)
    with client(monkeypatch, route) as x:
        for value in (0, -1, 86400001, True, "1", 1.0, None):
            with pytest.raises(ValueError):
                x.audit_snapshots(timeout_ms=value)
        assert not route.calls
        s = x.generate("X", max_tokens=1).snapshot
        check = x.audit_snapshots(timeout_ms=86400000)
        assert isinstance(x.ready, api.DeltaReady) and isinstance(x.ready, api.CheckpointReady)
        assert isinstance(check, api.SnapshotAudit) and check.snapshot == s
        assert check.verified == 1 and check.latest_bytes == check.verified_bytes == 40
        assert check.increment_bytes == check.scratch_bytes == check.elapsed_ms == 0
        assert route.calls[-1] == {"op": "audit_snapshots", "id": 2, "timeout_ms": 86400000}
    assert route.stops == [True]


@pytest.mark.parametrize(
    "bad",
    [
        {"protocol": "titan-session/4"},
        {"snapshot_codec": "raw"},
        {"snapshot_codec": None},
        {"protocol": "titan-session/3", "snapshot_codec": "raw"},
        {"history": True},
        {"snapshot_bytes": 1},
        {"snapshot_budget_bytes": 65535},
        {"slots": 4},
    ],
)
def test_refuse_downgrade(monkeypatch, bad):
    route = Route(hello=READY | bad)
    with pytest.raises(api.TitanProtocolError):
        client(monkeypatch, route)
    assert not route.calls and route.stops == [False]


@pytest.mark.parametrize(
    "bad",
    [
        {"protocol": "titan-session/4"},
        {"snapshot_bytes": 40},
        {"snapshot_bytes": 799},
        {"snapshot_bytes": 801},
        {"snapshots": 2},
        {"snapshots": 0},
        {"latest_snapshot_tokens": 1},
        {"path": "checkpoint"},
        {"captured": 0},
        {"captured": True},
        {"skipped": 1},
        {"path": "answer_cache"},
        {"unexpected": 0},
    ],
)
def test_refuse_false_capture(monkeypatch, bad):
    route = Route(answer() | bad, hello=READY)
    with client(monkeypatch, route) as x, pytest.raises(api.TitanProtocolError):
        x.generate("X", max_tokens=1)
    assert len(route.calls) == 1 and route.stops == [False]


@pytest.mark.parametrize(
    "bad",
    [
        {"event": "status"},
        {"protocol": "titan-session/4"},
        {"id": 1},
        {"verified": True},
        {"verified": 0},
        {"verified": 2},
        {"verified_bytes": 0},
        {"verified_bytes": False},
        {"snapshot_full_raw_bytes": 41},
        {"snapshot_full_raw_bytes": True},
        {"snapshot_latest_bytes": 39},
        {"snapshot_older_tail_bytes": 1},
        {"snapshot_older_tail_bytes": False},
        {"snapshot_last_logical_increment": 16},
        {"snapshot_last_logical_increment": False},
        {"scratch_bytes": 1},
        {"scratch_bytes": False},
        {"elapsed_ms": -1},
        {"elapsed_ms": True},
        {"completed": 2},
        {"epoch": 1},
        {"retained_tokens": 2},
        {"retained_kv_bytes": 47},
        {"snapshot_bytes": 799},
        {"snapshots": 0},
        {"latest_snapshot_tokens": 1},
        {"unexpected": 0},
        {"peak_payload_bytes": 2100},
    ],
)
def test_inconsistent_audit(monkeypatch, bad):
    route = Route(answer(), report(**bad), hello=READY)
    with client(monkeypatch, route) as x:
        x.generate("X", max_tokens=1)
        with pytest.raises(api.TitanProtocolError):
            x.audit_snapshots()
        assert x.pid is None
    assert len(route.calls) == 2 and route.stops == [False]


def test_missing_field(monkeypatch):
    item = report()
    del item["scratch_bytes"]
    route = Route(answer(), item, hello=READY)
    with client(monkeypatch, route) as x:
        x.generate("X", max_tokens=1)
        with pytest.raises(api.TitanProtocolError):
            x.audit_snapshots()
    assert len(route.calls) == 2 and route.stops == [False]


@pytest.mark.parametrize("reason", ["cancelled", "deadline"])
def test_recovered(monkeypatch, reason):
    status = dict(raw["status"](3), protocol=PROTOCOL, retained_tokens=0, retained_kv_bytes=0, **raw["EMPTY"])
    event = {"event": "error", "reason": reason, "id": 2}
    route = Route(answer(), event, status, dict(answer(), id=4, completed=2), hello=READY)
    with client(monkeypatch, route) as x:
        x.generate("X", max_tokens=1)
        with pytest.raises(api.TitanRequestError) as err:
            x.audit_snapshots()
        assert err.value.code == reason and x.status().checkpoints == api.CheckpointState()
        assert x.generate("X", max_tokens=1).prefix.path == "cold"
    assert [q["id"] for q in route.calls] == [1, 2, 3, 4]


def test_exclusive(monkeypatch):
    route = Route(raw["s7"]["legacy"]["delta"](), answer(), hello=READY)
    with client(monkeypatch, route) as x:

        def nested(_):
            with pytest.raises(api.TitanBusy):
                x.audit_snapshots()

        assert x.generate("X", max_tokens=1, on_bytes=nested).output == "A"
    assert len(route.calls) == 1


def three():
    return dict(
        answer(),
        input_tokens=7,
        prompt_tokens_evaluated=7,
        forwarded_tokens=7,
        retained_tokens=7,
        kv_bytes=112,
        retained_kv_bytes=112,
        latest_snapshot_tokens=6,
        snapshots=3,
        snapshot_bytes=864,
        captured=3,
    )


def audited(**values):
    return (
        report(
            verified=3,
            verified_bytes=240,
            snapshot_full_raw_bytes=240,
            snapshot_latest_bytes=120,
            snapshot_last_logical_increment=56,
            retained_tokens=7,
            retained_kv_bytes=112,
            latest_snapshot_tokens=6,
            snapshots=3,
            snapshot_bytes=864,
        )
        | values
    )


@pytest.mark.parametrize(
    "bad",
    [
        {"snapshot_last_logical_increment": 0},
        {"snapshot_last_logical_increment": 96},
        {"snapshot_last_logical_increment": 55},
        {"snapshot_last_logical_increment": 57},
        {"snapshot_latest_bytes": 80},
        {"verified_bytes": 200, "snapshot_full_raw_bytes": 200},
        {"verified_bytes": 241, "snapshot_full_raw_bytes": 241},
        {"verified_bytes": 360, "snapshot_full_raw_bytes": 360},
    ],
)
def test_unreachable_lengths(monkeypatch, bad):
    route = Route(three(), audited(**bad), hello=READY)
    with client(monkeypatch, route) as x:
        x.generate("abc", max_tokens=1)
        with pytest.raises(api.TitanProtocolError):
            x.audit_snapshots()
    assert len(route.calls) == 2 and route.stops == [False]


def test_shorter_query_keeps_older_cuts(monkeypatch):
    short = dict(
        answer(),
        id=3,
        completed=2,
        captured=0,
        skipped=1,
        latest_snapshot_tokens=6,
        snapshots=3,
        snapshot_bytes=864,
    )
    long = dict(
        three(),
        id=4,
        completed=3,
        captured=0,
        path="checkpoint",
        prompt_tokens_evaluated=1,
        reused_tokens=6,
        forwarded_tokens=1,
    )
    route = Route(three(), audited(), short, long, hello=READY)
    with client(monkeypatch, route) as x:
        initial = x.generate("abc", max_tokens=1)
        assert x.audit_snapshots().snapshot == initial.snapshot
        assert x.generate("X", max_tokens=1).snapshot.retained_tokens == 3
        hit = x.generate("abc", max_tokens=1, prefix=api.PrefixPolicy(restore_only=True))
        assert hit.prefix.reused_tokens == 6
    assert len(route.calls) == 4 and route.stops == [True]
