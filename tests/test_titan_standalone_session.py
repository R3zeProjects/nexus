"""S6 C: deterministic transport substitution, active request and retirement."""

from __future__ import annotations

import json
import threading

import pytest

from nexus_simple import _standalone_io as io
from nexus_simple import standalone as api

PIN = "1" * 64
BASE = {
    "protocol": "titan-session/2",
    "scope": "resident_plain_text",
    "backend": "cpu",
    "epoch": 0,
    "completed": 0,
    "peak_payload_bytes": 2088,
    "live_payload_bytes": 0,
}
READY = dict(
    BASE,
    event="ready",
    profile="direct",
    preflight="bos_forward",
    history=False,
    cross_request_kv=False,
    stream=True,
    cancellation=True,
    deadline=True,
    context=8,
    vocabulary=261,
)


def success(number, completed=1, epoch=0):
    return dict(
        BASE,
        event="result",
        id=number,
        epoch=epoch,
        completed=completed,
        generation=True,
        input_tokens=3,
        generated_tokens=1,
        kv_bytes=48,
        workspace_bound_bytes=3312,
        finish_reason="length",
        token_ids=[260],
        output="A",
    )


def delta(number=1):
    return {"event": "delta", "id": number, "bytes": [65]}


def error(number, reason):
    return {"event": "error", "id": number, "reason": reason}


class Route:
    version = 1
    worker_sha256 = PIN

    def __init__(self, *rows, hello=READY):
        self.rows = [hello, *rows]
        self.calls = []
        self.deadlines = []
        self.opened = []
        self.stops = []
        self.checked = 0
        self.signals = 0
        self.marker = False
        self.pid = 42
        self.fail_signal = False
        self.overflow = False

    def start(self, spec, deadline):
        self.opened.append((spec, deadline))
        return self

    def identify(self):
        self.checked += 1

    def boundary(self):
        if self.overflow:
            raise api.TitanProtocolError("unsolicited_output")

    def send(self, data, deadline):
        self.calls.append(json.loads(data))
        self.deadlines.append(deadline)

    def receive(self, deadline):
        self.deadlines.append(deadline)
        row = self.rows.pop(0)
        if isinstance(row, BaseException):
            raise row
        return json.dumps(row).encode() + b"\n"

    def signal(self):
        if self.fail_signal:
            raise api.TitanProcessError("cancel_channel_error")
        self.signals += 1
        self.marker = True

    def clear(self):
        self.marker = False

    def shutdown(self, graceful):
        self.stops.append(graceful)
        self.pid = None
        self.marker = False


def session(monkeypatch, route, **kwargs):
    monkeypatch.setattr(io, "start", route.start)
    return api.TitanSession(worker="/explicit/worker", model="/explicit/model", sha256=PIN, **kwargs)


def test_open_interchange_and_rollback(monkeypatch):
    class Other(Route):
        pid = 22

    for klass in (Route, Other, Route):
        route = klass(
            success(1),
            dict(BASE, event="status", id=2, completed=1),
            dict(BASE, event="reset", id=3, epoch=1),
            success(4, epoch=1),
        )
        with session(monkeypatch, route) as client:
            assert not client.cancel() and route.signals == 0
            assert (
                client.ready.protocol == "titan-session/2"
                and client.worker_sha256 == PIN
                and route.checked == 1
            )
            assert client.generate("X", max_tokens=1).output == "A"
            assert client.status().completed == 1
            assert client.reset().epoch == 1
            assert client.generate("X", max_tokens=1).snapshot.epoch == 1
            assert route.calls[0] == {
                "id": 1,
                "op": "generate",
                "prompt": "X",
                "timeout_ms": 120000,
                "max_tokens": 1,
                "stream": False,
            }
        client.close()
        assert not client.cancel() and client.pid is None
        assert [q["id"] for q in route.calls] == [1, 2, 3, 4]
        assert route.stops == [True] and not route.rows and len(route.opened) == 1
        with pytest.raises(api.TitanProcessError, match="closed"):
            client.status()
        with pytest.raises(api.TitanProcessError, match="closed"):
            client.__enter__()


def test_input_rejection_does_not_consume_an_id(monkeypatch):
    route = Route(success(1))
    with session(monkeypatch, route) as client:
        for kwargs in ({"max_tokens": 0}, {"timeout_ms": False}, {"on_bytes": 0}):
            with pytest.raises(ValueError):
                client.generate("X", **kwargs)
        with pytest.raises(ValueError):
            client.generate("\0")
        assert not route.calls and not client.cancel()
        assert client.generate("X", max_tokens=1).output == "A"


@pytest.mark.parametrize(
    "code", ["deadline", "cancelled", "invalid_output_utf8", "context_exceeded", "cancel_channel_error"]
)
def test_request_error_recovers(monkeypatch, code):
    route = Route(error(1, code), success(2))
    with session(monkeypatch, route) as client:
        with pytest.raises(api.TitanRequestError) as exc:
            client.generate("X")
        assert exc.value.code == code and exc.value.request_id == 1
        assert not client.cancel() and client.pid == 42
        assert client.generate("X", max_tokens=1).snapshot.completed == 1
        assert len(route.calls) == 2


def test_cancel_from_callback_and_busy(monkeypatch):
    route = Route(delta(), error(1, "cancelled"), success(2))
    with session(monkeypatch, route) as client:

        def consume(part):
            assert part == b"A"
            for nested in (client.status, client.reset, client.close, lambda: client.generate("X")):
                with pytest.raises(api.TitanBusy):
                    nested()
            assert client.cancel() and client.cancel() and route.marker

        with pytest.raises(api.TitanRequestError, match="cancelled"):
            client.generate("X", on_bytes=consume)
        assert not route.marker and not client.cancel() and route.calls[0]["stream"] is True
        assert len(set(route.deadlines[1:])) == 1
        assert client.generate("X", max_tokens=1).output == "A"


def test_competing_cancel(monkeypatch):
    entered = threading.Event()
    resume = threading.Event()
    route = Route(delta(), error(1, "cancelled"), success(2))
    errors = []
    with session(monkeypatch, route) as client:

        def pause(_):
            entered.set()
            assert resume.wait(5)

        def work():
            try:
                client.generate("X", on_bytes=pause)
            except api.TitanError as exc:
                errors.append(exc)

        worker = threading.Thread(target=work)
        worker.start()
        try:
            assert entered.wait(5)
            with pytest.raises(api.TitanBusy):
                client.close()
            with pytest.raises(api.TitanBusy):
                client.status()
            assert client.cancel()
        finally:
            resume.set()
            worker.join(5)
        assert not worker.is_alive() and len(errors) == 1
        assert isinstance(errors[0], api.TitanRequestError) and errors[0].code == "cancelled"
        assert not client.cancel() and not route.marker
        assert client.generate("X", max_tokens=1).output == "A"


def test_late_cancel_does_not_retract_result(monkeypatch):
    route = Route(delta(), success(1), success(2, completed=2))
    with session(monkeypatch, route) as client:
        assert client.generate("X", max_tokens=1, on_bytes=lambda _: client.cancel()).output == "A"
        assert not route.marker and route.signals == 1
        assert client.generate("X", max_tokens=1).snapshot.completed == 2


@pytest.mark.parametrize("race", ["won", "lost", "communication"])
def test_callback_exception_primary(monkeypatch, race):
    done = success(1) if race == "won" else error(1, "cancelled")
    route = Route(delta(), done, success(2, completed=2 if race == "won" else 1))
    if race == "communication":
        route.fail_signal = True
    seen = []
    original = RuntimeError("caller")

    def fail(chunk):
        seen.append(chunk)
        raise original

    with session(monkeypatch, route) as client:
        with pytest.raises(RuntimeError) as exc:
            client.generate("X", max_tokens=1, on_bytes=fail)
        assert seen == [b"A"] and exc.value is original
        if race == "communication":
            assert client.pid is None and route.stops == [False]
        else:
            assert client.generate("X", max_tokens=1).output == "A"
            assert route.signals == 1 and not route.marker


def test_callback_stops_after_first_exception(monkeypatch):
    route = Route(delta(), delta(), error(1, "cancelled"), success(2))
    pieces = []

    def fail(item):
        pieces.append(item)
        raise LookupError("client")

    with session(monkeypatch, route) as client:
        with pytest.raises(LookupError):
            client.generate("X", max_tokens=3, on_bytes=fail)
        assert pieces == [b"A"] and client.generate("X", max_tokens=1).output == "A"


@pytest.mark.parametrize(
    "failure",
    [
        error(1, "model_source_changed"),
        error(1, "model_file_io_error"),
        error(1, "internal_error"),
        api.TitanProcessError("transport_timeout"),
        api.TitanProcessError("worker_eof"),
        success(2),
        dict(success(1), protocol="titan-session/1"),
        KeyboardInterrupt(),
    ],
)
def test_retirement_no_resend(monkeypatch, failure):
    route = Route(failure)
    with session(monkeypatch, route) as client:
        with pytest.raises((api.TitanError, KeyboardInterrupt)):
            client.generate("X", max_tokens=1)
        assert client.pid is None and not client.cancel()
        with pytest.raises(api.TitanProcessError):
            client.generate("Y")
    assert len(route.calls) == 1 and len(route.opened) == 1 and route.stops == [False]


def test_late_extra_frame_rejected_before_next_write(monkeypatch):
    route = Route(success(1))
    with session(monkeypatch, route) as client:
        assert client.generate("X", max_tokens=1).output == "A"
        route.overflow = True
        with pytest.raises(api.TitanProtocolError):
            client.status()
    assert len(route.calls) == 1 and route.stops == [False]


@pytest.mark.parametrize(
    "response",
    [
        dict(READY, protocol="titan-session/1"),
        dict(READY, profile="staged"),
        {"event": "fatal", "reason": "model_source_closed"},
        api.TitanProcessError("transport_timeout"),
    ],
)
def test_startup_failure_closes(monkeypatch, response):
    route = Route(hello=response)
    with pytest.raises(api.TitanError):
        session(monkeypatch, route)
    assert not route.calls and len(route.opened) == 1 and route.stops == [False]


def test_substituted_image_or_driver_rejected(monkeypatch):
    for name, value in (("worker_sha256", "0" * 64), ("version", True), ("version", 2)):
        route = Route()
        setattr(route, name, value)
        with pytest.raises(api.TitanError):
            session(monkeypatch, route)
        assert route.stops == [False] and not route.calls


@pytest.mark.parametrize("key", ["startup_timeout_ms", "transport_timeout_ms"])
def test_deadline_types(monkeypatch, key):
    route = Route()
    for n in (False, "1", 0, -1, 86400001, 1.5):
        with pytest.raises(ValueError):
            session(monkeypatch, route, **{key: n})
    assert not route.opened
