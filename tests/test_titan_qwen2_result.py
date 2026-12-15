"""Strict decoding of S25 results, including the reserved vs executed position distinction."""

import json
from dataclasses import FrozenInstanceError

import pytest

from nexus_simple import qwen2_cpu as api
from nexus_simple import standalone as session

ROW = {
    "event": "result",
    "protocol": "titan-qwen2-text/1",
    "profile": "qwen2-dense-cpu/1",
    "backend": "cpu",
    "generation": True,
    "finish_reason": "eos",
    "prefill": 1,
    "decode": 1,
    "kv_rows": 2,
    "history": 4,
    "outputs": 2,
    "kv_bytes": 384,
    "scratch_bytes": 6880,
    "work_bytes": 7264,
    "window_bytes": 256,
    "peak_payload_bytes": 250,
    "live_payload_bytes": 0,
    "ids": [65, 262],
    "text": "A",
}


def frame(record):
    return json.dumps(record).encode() + b"\n"


def decode(data, code=0, output="text", stop="eos"):
    return api._result(data, code, "3" * 64, steps=3, stop=stop, output=output, window=256, work=7264)


def test_literal_result():
    out = decode(frame(ROW))
    assert out.output == "A" and out.token_ids == (65, 262)
    assert (out.finish_reason, out.worker_sha256) == ("eos", "3" * 64)
    assert (out.prefill, out.decode, out.history, out.kv_rows, out.work_bytes) == (1, 1, 4, 2, 7264)
    assert "token_ids" not in repr(out) and "output=" not in repr(out)
    with pytest.raises(FrozenInstanceError):
        out.prefill = 1
    with pytest.raises(session.TitanProtocolError):
        decode(frame(ROW), stop="length")
    with pytest.raises(session.TitanProtocolError):
        decode(frame(ROW), output="bytes")


@pytest.mark.parametrize(
    "change",
    [
        {"generation": 1},
        {"protocol": "titan-qwen2-ids/1"},
        {"backend": "gpu"},
        {"profile": "direct"},
        {"outputs": True},
        {"ids": [True, 262]},
        {"ids": [65, 262144]},
        {"ids": []},
        {"outputs": 0},
        {"finish_reason": "length"},
        {"finish_reason": "cancelled"},
        {"prefill": 0},
        {"decode": 2},
        {"kv_rows": 1},
        {"kv_rows": 0},
        {"history": 0},
        {"history": 257},
        {"prefill": 32767},
        {"kv_bytes": 256, "work_bytes": 7136},
        {"work_bytes": 7265, "scratch_bytes": 6881},
        {"window_bytes": 255},
        {"live_payload_bytes": 1},
        {"peak_payload_bytes": 257},
        {"extra": "no"},
        {"text": "\udc00"},
        {"text": None},
        {"bytes_hex": "4141"},
    ],
)
def test_bad_result(change):
    with pytest.raises(session.TitanProtocolError):
        decode(frame({**ROW, **change}))


def test_json_and_output_limits():
    good = frame(ROW)
    for line in (good[:-1], good * 2, b'{"event":"error",' + good[1:], b"{}\n", b"\xff\n"):
        with pytest.raises(session.TitanProtocolError):
            decode(line)
    value = "\0" * (1 << 20)
    big = frame(dict(ROW, text=value))
    with pytest.raises(session.TitanProtocolError):
        api.wire._read(big)  # v2-v7 line limit remains 1 MiB
    assert decode(big).output == value
    with pytest.raises(session.TitanProtocolError):
        decode(frame(dict(ROW, text=value + "a")))


def test_bytes_are_not_text():
    row = ROW.copy()
    del row["text"]
    assert decode(frame(dict(row, bytes_hex="00c3")), output="bytes").output == b"\0\xc3"
    for bad in ("C3", "c3 00", "0", "gg", "00" * ((1 << 20) + 1)):
        with pytest.raises(session.TitanProtocolError):
            decode(frame(dict(row, bytes_hex=bad)), output="bytes")


def test_exit_status_is_part_of_protocol():
    error = frame({"event": "error", "reason": "context_exceeded"})
    with pytest.raises(session.TitanRequestError, match="context_exceeded"):
        decode(error, 6)
    with pytest.raises(session.TitanProcessError, match="internal_error"):
        decode(frame({"event": "error", "reason": "internal_error"}), 5)
    with pytest.raises(session.TitanProcessError, match="unsupported_qwen2_text"):
        decode(frame({"event": "fatal", "reason": "invalid_arguments"}), 2)
    for data, code in ((frame(ROW), 6), (error, 5), (error, 0), (error, -9)):
        with pytest.raises((session.TitanProtocolError, session.TitanProcessError)):
            decode(data, code)
