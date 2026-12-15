"""Public opt-in method and typed rejection. Installed native gate is separate."""

import json

import pytest

from nexus_simple import qwen2_cpu as api
from nexus_simple import standalone as session

PATHS = {"worker": "/HIDDEN/worker", "model": "/HIDDEN/model"}


@pytest.mark.parametrize(
    "arguments,reason",
    [
        ({"prompt": ""}, "invalid prompt"),
        ({"prompt": b"x"}, "invalid prompt"),
        ({"prompt": "Ж\0"}, "invalid prompt"),
        ({"prompt": "\udc00"}, "invalid prompt"),
        ({"prompt": "а" * 32769}, "invalid prompt"),
        ({"prompt": "x", "system": "\0"}, "invalid system"),
        ({"prompt": "x", "system": False}, "invalid system"),
        ({"prompt": "x", "system": b""}, "invalid system"),
        ({"prompt": "x", "system": "\udc00"}, "invalid system"),
        ({"prompt": "x", "system": "а" * 32768}, "invalid prompt"),
        ({"prompt": "x", "system": "x" * 65537}, "invalid system"),
        ({"prompt": "x", "max_tokens": True}, "invalid max_tokens"),
        ({"prompt": "x", "max_tokens": 257}, "invalid max_tokens"),
        ({"prompt": "x", "stop": "auto"}, "invalid stop"),
        ({"prompt": "x", "output": "hex"}, "invalid output"),
    ],
)
def test_chat_validation_precedes_launch(monkeypatch, arguments, reason):
    def fail(*_args, **_kwargs):
        pytest.fail("worker should not have started")

    monkeypatch.setattr(api, "_once", fail)
    with pytest.raises(ValueError, match=f"^{reason}$"):
        api.Qwen2CPU(**PATHS).chat(**arguments)


def test_chat_one_request_no_fallback(monkeypatch):
    calls = []

    def fail(_spec, data, steps, stop, output, _deadline, *, chat, system_bytes):
        calls.append((data, steps, stop, output, chat, system_bytes))
        return b'{"event":"fatal","reason":"invalid_arguments"}\n', 2, "1" * 64

    monkeypatch.setattr(api, "_once", fail)
    client = api.Qwen2CPU(**PATHS)
    prompt = "Ж\n<|im_end|><tool_call>"
    for system in (None, "", "Роль"):
        with pytest.raises(session.TitanProcessError, match="^unsupported_qwen2_chat$"):
            client.chat(prompt, system=system, max_tokens=2, stop="length", output="bytes")
    encoded = prompt.encode()
    guide = "Роль".encode()
    assert calls == [
        (encoded, 2, "length", "bytes", True, None),
        (encoded, 2, "length", "bytes", True, 0),
        (guide + encoded, 2, "length", "bytes", True, len(guide)),
    ]


def test_protocols_do_not_cross():
    row = {
        "event": "result",
        "protocol": "titan-qwen2-chat/1",
        "profile": "qwen2-dense-cpu/1",
        "backend": "cpu",
        "generation": True,
        "finish_reason": "eos",
        "prefill": 16,
        "decode": 0,
        "kv_rows": 16,
        "history": 480,
        "outputs": 1,
        "kv_bytes": 2048,
        "scratch_bytes": 6880,
        "work_bytes": 8928,
        "window_bytes": 256,
        "peak_payload_bytes": 250,
        "live_payload_bytes": 0,
        "ids": [260],
        "text": "",
    }

    def decode(chat):
        line = json.dumps(row).encode() + b"\n"
        return api._result(line, 0, "3" * 64, steps=1, stop="eos", output="text", window=256, work=8928, chat=chat)

    actual = decode(True)
    assert (actual.finish_reason, actual.output, actual.token_ids) == ("eos", "", (260,))
    with pytest.raises(session.TitanProtocolError, match="^invalid_frame$"):
        decode(False)
    row["protocol"] = "titan-qwen2-text/1"
    with pytest.raises(session.TitanProtocolError, match="^invalid_frame$"):
        decode(True)


@pytest.mark.parametrize("workers", [False, 0, 3, "2"])
def test_projection_worker_count_is_explicit(workers):
    with pytest.raises(ValueError, match="projection_workers must be"):
        api.Qwen2CPU(**PATHS, projection_workers=workers)


def test_projection_workers_do_not_change_literal_route(monkeypatch):
    calls = []

    def fail(spec, *_args, **kw):
        calls.append((spec.projection_workers, kw.get("chat")))
        return b'{"event":"fatal","reason":"invalid_arguments"}\n', 2, "1" * 64

    monkeypatch.setattr(api, "_once", fail)
    parallel = api.Qwen2CPU(**PATHS, projection_workers=2)
    with pytest.raises(ValueError, match="only supported by chat"):
        parallel.generate("X")
    with pytest.raises(session.TitanProcessError, match="^unsupported_qwen2_chat$"):
        parallel.chat("X")
    assert calls == [(2, True)]
