"""S6 A: protocol contracts. Fixtures follow real S5b CPU output fields."""

from __future__ import annotations

import json

import pytest

from nexus_simple import _standalone_wire as w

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
RESULT = dict(
    BASE,
    event="result",
    id=1,
    generation=True,
    completed=1,
    input_tokens=3,
    generated_tokens=3,
    kv_bytes=80,
    workspace_bound_bytes=3328,
    finish_reason="length",
    token_ids=[260] * 3,
    output="AAA",
)


def line(obj):
    return json.dumps(obj, separators=(",", ":")).encode() + b"\n"


def exchange(*, stream=False):
    start = w.read_ready(line(READY), "direct")
    return w.Exchange(start, start.initial, w.generation(1, "X", 3, 120000, stream))


def delta(*values):
    return line({"event": "delta", "bytes": list(values), "id": 1})


def test_generation_bounds_and_escaping():
    for text in (" ", "X\nY\r\n", "\t", '"é \u0301Привет🏠"', "я" * 32768, "\x01" * 65536):
        for n, t in ((1, 1), (256, 86400000)):
            cmd = w.generation(2**64 - 1, text, n, t, True)
            assert cmd.number == 2**64 - 1 and cmd.steps == n and cmd.timeout_ms == t and cmd.stream is True
            assert cmd.body.count(b"\n") == 1 and cmd.body.endswith(b"\n") and b"\r" not in cmd.body
            assert len(cmd.body) - 1 <= 1 << 20
            assert json.loads(cmd.body) == {
                "op": "generate",
                "id": 2**64 - 1,
                "prompt": text,
                "max_tokens": n,
                "timeout_ms": t,
                "stream": True,
            }
    assert json.loads(w.control(1, "status").body) == {"id": 1, "op": "status"}


@pytest.mark.parametrize(
    ("index", "bad"),
    [
        (0, 0),
        (0, 2**64),
        (0, False),
        (0, "1"),
        (1, None),
        (1, ""),
        (1, b"ok"),
        (1, "x\0x"),
        (1, "\ud800"),
        (1, "é" * 32769),
        (2, 0),
        (2, -1),
        (2, 257),
        (2, True),
        (2, 1.0),
        (2, "2"),
        (3, 0),
        (3, 86400001),
        (3, True),
        (3, 2.5),
        (4, None),
        (4, 0),
        (4, 1),
    ],
)
def test_invalid_generation(index, bad):
    args = [1, "X", 3, 120000, True]
    args[index] = bad
    with pytest.raises(ValueError):
        w.generation(*args)


def test_invalid_control():
    for number, op in (
        (0, "reset"),
        (2**64, "status"),
        (True, "reset"),
        (1, "quit"),
        (1, "generate"),
        (1, "audit"),
    ):
        with pytest.raises(ValueError):
            w.control(number, op)


def test_real_ready_profiles_and_startup_refusal():
    for profile in ("direct", "staged"):
        r = w.read_ready(line(dict(READY, profile=profile)), profile)
        assert r.protocol == "titan-session/2" and r.profile == profile and r.backend == "cpu"
        assert r.context == 8 and r.vocabulary == 261 and r.initial == w.Snapshot(0, 0, 2088, 0)
    with pytest.raises(w.TitanProcessError) as err:
        w.read_ready(line({"event": "fatal", "reason": "model_file_io_error"}), "direct")
    assert err.value.code == "model_file_io_error"


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("event", "status"),
        ("protocol", "titan-session/1"),
        ("backend", "CPU"),
        ("profile", "staged"),
        ("scope", "chat"),
        ("preflight", "metadata"),
        ("history", True),
        ("cross_request_kv", True),
        ("deadline", 1),
        ("cancellation", False),
        ("stream", False),
        ("epoch", False),
        ("completed", 1),
        ("context", 0),
        ("context", 4097),
        ("vocabulary", 259),
        ("vocabulary", 262145),
        ("live_payload_bytes", 1),
        ("peak_payload_bytes", 0),
        ("peak_payload_bytes", 2**20 + 1),
        ("unexpected", None),
    ],
)
def test_ready_mismatch(key, bad):
    with pytest.raises(w.TitanProtocolError):
        w.read_ready(line({**READY, key: bad}), "direct")


def test_bad_frames_and_private_diagnostics():
    with pytest.raises(w.TitanProtocolError):
        w.read_ready(b'{"event":"ready",' + line(READY)[1:], "direct")
    for raw in (
        b'{"event":"ready","event":"ready"}\n',
        b"{}\r\n",
        line(READY).rstrip(),
        b'{"x":4.5}\n',
        b'{"n":1e9}\n',
        b'{"n":NaN}\n',
        b'{"n":Infinity}\n',
        b'{"n":' + b"9" * 7000 + b"}\n",
        b"null\n",
        b"[]\n",
        b"{}{}\n",
        b"{}\n{}\n",
        b"\xff\n",
        b"[" * 2048 + b"]" * 2048 + b"\n",
        b" " * (1 << 20) + line(READY),
        line({"event": "fatal", "reason": "/private/MY_SECRET"}),
        line(dict(READY, id=1)),
        line(dict(READY, profile="MY_SECRET")),
    ):
        with pytest.raises(w.TitanProtocolError) as err:
            w.read_ready(raw, "direct")
        assert "MY_SECRET" not in str(err.value)


def test_status_reset_and_counts():
    hello = w.read_ready(line(READY), "direct")
    state = w.Snapshot(5, 1, 2088, 0)
    for kind, epoch, completed in (("status", 5, 1), ("reset", 6, 0)):
        cmd = w.control(10, kind)

        def consume(frame, cmd=cmd):
            return w.Exchange(hello, state, cmd).feed(line(frame))

        good = dict(BASE, event=kind, id=10, epoch=epoch, completed=completed)
        assert consume(good) == w.Snapshot(epoch, completed, 2088, 0)
        for key, bad in (
            ("epoch", epoch + 1),
            ("completed", completed + 1),
            ("event", "ready"),
            ("id", "10"),
            ("backend", "GPU"),
            ("peak_payload_bytes", 1),
            ("live_payload_bytes", 10),
            ("output", ""),
            ("generation", False),
        ):
            with pytest.raises(w.TitanProtocolError):
                consume({**good, key: bad})


def test_results_and_eos():
    x = exchange()
    r = x.feed(line(RESULT))
    assert r.output == "AAA" and r.token_ids == (260, 260, 260) and r.input_tokens == 3
    assert r.generated_tokens == 3 and r.finish_reason == "length" and r.snapshot.completed == 1
    assert (r.kv_bytes, r.workspace_bound_bytes) == (80, 3328)
    with pytest.raises(w.TitanProtocolError):
        x.feed(line(RESULT))
    for n in (0, 1, 2):
        eos = dict(RESULT, output="A" * n, token_ids=[260] * n, generated_tokens=n, finish_reason="stop")
        assert exchange().feed(line(eos)).generated_tokens == n


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("event", "error"),
        ("id", True),
        ("id", 2),
        ("protocol", "titan-session/1"),
        ("epoch", 1),
        ("completed", 0),
        ("generation", 1),
        ("input_tokens", 0),
        ("input_tokens", 6),
        ("generated_tokens", 2),
        ("generated_tokens", False),
        ("finish_reason", "stop"),
        ("finish_reason", "other"),
        ("token_ids", [0, 0, 261]),
        ("token_ids", [-1, 1, 1]),
        ("token_ids", [1, True, 3]),
        ("token_ids", "111"),
        ("token_ids", [1, 2]),
        ("kv_bytes", 0),
        ("workspace_bound_bytes", 0),
        ("workspace_bound_bytes", 2**27),
        ("output", "\ud800"),
        ("output", "a" * 769),
        ("output", None),
        ("peak_payload_bytes", 2087),
        ("extra", False),
    ],
)
def test_result_mismatch(key, bad):
    with pytest.raises(w.TitanProtocolError):
        exchange().feed(line({**RESULT, key: bad}))


def test_raw_bytes_are_not_characters():
    live = exchange(stream=True)
    for b in (195, 169, 0):
        assert live.feed(delta(b)) == bytes([b])
    r = live.feed(line(dict(RESULT, output="é\u0000", token_ids=[198, 172, 3])))
    assert r.output == "é\u0000"
    live = exchange(stream=True)
    assert live.feed(delta(1, 2, 255)) == b"\x01\x02\xff"
    with pytest.raises(w.TitanRequestError) as err:
        live.feed(line({"event": "error", "id": 1, "reason": "invalid_output_utf8"}))
    assert err.value.code == "invalid_output_utf8" and err.value.request_id == 1
    with pytest.raises(w.TitanProtocolError):
        live.feed(delta(65))


def test_delta_contract():
    for raw in (
        delta(),
        delta(256),
        delta(-1),
        delta(1.5),
        delta(True),
        delta(*([0] * 257)),
        line({"event": "delta", "id": 1, "bytes": None}),
        line({"event": "delta", "id": 2, "bytes": [1]}),
        line({"event": "delta", "id": 1, "bytes": [1], "extra": 1}),
        line({"event": "error", "id": 2, "reason": "cancelled"}),
        line({"event": "error", "reason": "cancelled"}),
        line({"event": "error", "id": 1, "reason": "bad/path here"}),
    ):
        with pytest.raises(w.TitanProtocolError):
            exchange(stream=True).feed(raw)
    with pytest.raises(w.TitanProtocolError):
        exchange().feed(delta(65))
    live = exchange(stream=True)
    for _ in range(3):
        assert live.feed(delta(65)) == b"A"
    with pytest.raises(w.TitanProtocolError):
        live.feed(delta(65))
    for raw in ((), (65,), (65, 66, 65)):
        live = exchange(stream=True)
        for b in raw:
            live.feed(delta(b))
        with pytest.raises(w.TitanProtocolError):
            live.feed(line(RESULT))
    live = exchange(stream=True)
    for _ in range(2):
        live.feed(delta(65))
    with pytest.raises(w.TitanProtocolError):
        live.feed(line(dict(RESULT, output="AA", token_ids=[260], generated_tokens=1, finish_reason="stop")))
