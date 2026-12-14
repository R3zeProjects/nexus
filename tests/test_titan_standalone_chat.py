"""S11: strict single-turn mode, no silent protocol changes or controller retries."""

from __future__ import annotations

import json
import runpy
from pathlib import Path

import pytest

from nexus_simple import _standalone_io as io
from nexus_simple import _standalone_wire as wire
from nexus_simple import standalone as api

previous = runpy.run_path(str(Path(__file__).parent / "test_titan_standalone_answers.py"))
old = previous["legacy"]
Route = old["Route"]
MODE = {"scope": "resident_single_turn", "protocol": "titan-session/7"}
INFO = {"chat_status": "ready", "chat_template": "chatml"}
READY = old["READY"] | MODE | INFO
RESULT = old["success"](1) | MODE | {"input_kind": "chat"}


def start(monkeypatch, route, **options):
    monkeypatch.setattr(io, "start", route.start)
    return api.TitanSession(**({"worker": "/explicit", "model": "/weights", "chat_enabled": True} | options))


def line(obj):
    return json.dumps(obj, separators=(",", ":")).encode() + b"\n"


def test_literal_catalog():
    names = [
        "bailing",
        "bailing-think",
        "bailing2",
        "chatglm3",
        "chatglm4",
        "chatml",
        "command-r",
        "deepseek",
        "deepseek-ocr",
        "deepseek2",
        "deepseek3",
        "exaone-moe",
        "exaone3",
        "exaone4",
        "falcon3",
        "gemma",
        "gigachat",
        "glmedge",
        "gpt-oss",
        "granite",
        "granite-4.0",
        "granite-4.1",
        "grok-2",
        "hunyuan-dense",
        "hunyuan-moe",
        "hunyuan-vl",
        "kimi-k2",
        "llama2",
        "llama2-sys",
        "llama2-sys-bos",
        "llama2-sys-strip",
        "llama3",
        "llama4",
        "megrez",
        "minicpm",
        "mistral-v1",
        "mistral-v3",
        "mistral-v3-tekken",
        "mistral-v7",
        "mistral-v7-tekken",
        "monarch",
        "openchat",
        "orion",
        "pangu-embedded",
        "phi3",
        "phi4",
        "rwkv-world",
        "seed_oss",
        "smolvlm",
        "solar-open",
        "vicuna",
        "vicuna-orca",
        "yandex",
        "zephyr",
    ]
    assert len(names) == len(set(names)) == 54
    for name in names:
        ready = wire.read_ready(line(dict(READY, chat_template=name)), "direct", chat_enabled=True)
        assert isinstance(ready, api.ChatReady) and ready.chat_status == "ready"
        assert ready.protocol == MODE["protocol"] and ready.chat_template == name
        assert ready.retention.initial == ready.initial and ready.retention.protocol == "titan-session/2"


@pytest.mark.parametrize("value", (1, "yes", {}, [], None, 0.0, object()))
def test_invalid_mode_before_open(monkeypatch, value):
    route = Route()
    with pytest.raises(ValueError):
        start(monkeypatch, route, chat_enabled=value)
    assert not route.opened


@pytest.mark.parametrize(
    "value",
    (
        "",
        "CHATML",
        " chatml",
        "chatml ",
        "chatml\0",
        "chatml\n",
        "<|im_start|>",
        "{% if true %}chatml{% endif %}",
        None,
        1,
        [],
        {},
        False,
    ),
)
def test_unknown_template_not_trusted(monkeypatch, value):
    route = Route(hello=dict(READY, chat_template=value))
    with pytest.raises(api.TitanProtocolError):
        start(monkeypatch, route)
    assert len(route.opened) == 1 and route.stops == [False] and not route.calls


@pytest.mark.parametrize(
    "change",
    (
        {"protocol": "titan-session/2"},
        {"protocol": "titan-session/6"},
        {"scope": "resident_plain_text"},
        {"chat_status": "missing"},
        {"chat_status": "unsupported"},
        {"chat_status": "novel"},
        {"chat_status": []},
        {"chat_status": True},
        {"chat_status": "unknown", "chat_template": None},
        {"history": True},
        {"system": "SECRET"},
        {"input_kind": "chat"},
        {"cross_request_kv": True},
        {"profile": "staged"},
    ),
)
def test_mismatched_ready(monkeypatch, change):
    route = Route(hello=READY | change)
    with pytest.raises(api.TitanProtocolError):
        start(monkeypatch, route)
    assert route.stops == [False]


def test_plain_defaults_preserved(monkeypatch):
    route = Route(old["success"](1))
    with start(monkeypatch, route, chat_enabled=False) as client:
        assert type(client.ready) is api.Ready and client.ready.protocol == "titan-session/2"
        with pytest.raises(ValueError):
            client.generate("X", chat=True)
        with pytest.raises(ValueError):
            client.generate("X", system="")
        assert not route.calls
        result = client.generate("X", max_tokens=1)
        assert type(result) is api.Generation and result.output == "A"
        assert route.calls == [
            {"id": 1, "op": "generate", "prompt": "X", "max_tokens": 1, "timeout_ms": 120000, "stream": False}
        ]
    assert route.stops == [True]
    with pytest.raises(api.TitanProtocolError):
        start(monkeypatch, Route(hello=READY), chat_enabled=False)


@pytest.mark.parametrize(
    "state,why", (("missing", "missing_chat_template"), ("unsupported", "unsupported_chat_template"))
)
def test_no_hidden_plain_fallback(monkeypatch, state, why):
    ready = dict(READY, chat_status=state, chat_template=None)
    route = Route(old["error"](1, why), dict(RESULT, id=2, input_kind="plain"), hello=ready)
    with start(monkeypatch, route) as client:
        assert client.ready.chat_status == state and client.ready.chat_template is None
        with pytest.raises(api.TitanRequestError, match=why):
            client.generate("X", chat=True, max_tokens=1)
        assert len(route.calls) == 1 and route.calls[0]["chat"] is True
        plain = client.generate("X", max_tokens=1)
        assert type(plain) is api.TurnGeneration and plain.input_kind == "plain"
        assert len(route.calls) == 2 and "chat" not in route.calls[1]
    assert route.stops == [True]


@pytest.mark.parametrize("fake", (RESULT, old["delta"]()))
def test_no_output_for_missing_template(monkeypatch, fake):
    route = Route(fake, hello=dict(READY, chat_status="missing", chat_template=None))
    client = start(monkeypatch, route)
    parts = []
    with pytest.raises(api.TitanProtocolError):
        client.generate("X", max_tokens=1, chat=True, on_bytes=parts.append)
    assert len(route.calls) == 1 and route.stops == [False] and not parts


@pytest.mark.parametrize("message", (1, False, [], {}, "s\0t", "\ud800", "я" * 32769, "s" * 65537))
def test_invalid_system_no_send(monkeypatch, message):
    route = Route(RESULT, hello=READY)
    with start(monkeypatch, route) as client:
        with pytest.raises(ValueError):
            client.generate("X", max_tokens=1, chat=True, system=message)
        assert not route.calls
        assert client.generate("X", max_tokens=1, chat=True).input_kind == "chat"
        assert route.calls[0]["id"] == 1 and "system" not in route.calls[0]


@pytest.mark.parametrize("chat", (0, 1, "true", None, {}))
def test_invalid_flag_no_send(monkeypatch, chat):
    route = Route(hello=READY)
    with start(monkeypatch, route) as client:
        with pytest.raises(ValueError):
            client.generate("X", chat=chat)
        with pytest.raises(ValueError):
            client.generate("X", chat=False, system="")
        assert not route.calls


def test_chat_wire_and_privacy(monkeypatch):
    for system in ("", "я" * 32768, "<<SECRET>>\n{{.}} <s>"):
        route = Route(old["delta"](), RESULT, hello=READY)
        with start(monkeypatch, route) as client:
            assert len(route.opened) == 1 and route.opened[0][0].chat_enabled is True
            assert "SECRET" not in repr(wire.generation(1, "SECRET", 1, 60, True, chat=True, system=system))
            parts = []
            result = client.generate(
                "X", max_tokens=1, timeout_ms=60, chat=True, system=system, on_bytes=parts.append
            )
            assert isinstance(result, api.Generation) and isinstance(result, api.TurnGeneration)
            assert (
                result.input_kind == "chat"
                and result.output == "A"
                and result.token_ids == (260,)
                and parts == [b"A"]
            )
            assert route.calls == [
                {
                    "id": 1,
                    "op": "generate",
                    "prompt": "X",
                    "max_tokens": 1,
                    "timeout_ms": 60,
                    "stream": True,
                    "chat": True,
                    "system": system,
                }
            ]
        assert route.stops == [True]


@pytest.mark.parametrize(
    "change",
    (
        {"input_kind": "plain"},
        {"input_kind": False},
        {"input_kind": 1},
        {"input_kind": "Chat"},
        {"input_kind": None},
        {"protocol": "titan-session/2"},
        {"scope": "resident_plain_text"},
        {"system": "SECRET"},
        {"chat": True},
        {"chat_template": "chatml"},
    ),
)
def test_bad_result_retires_without_resend(monkeypatch, change):
    route = Route(RESULT | change, hello=READY)
    client = start(monkeypatch, route)
    with pytest.raises(api.TitanProtocolError):
        client.generate("X", chat=True, max_tokens=1)
    with pytest.raises(api.TitanProcessError):
        client.generate("X", max_tokens=1)
    assert len(route.calls) == 1 and route.stops == [False]


def test_missing_mode_wrong_control_and_doubled_key(monkeypatch):
    route = Route(old["success"](1) | MODE, hello=READY)
    with pytest.raises(api.TitanProtocolError):
        start(monkeypatch, route).generate("X", chat=True, max_tokens=1)
    route = Route(dict(old["BASE"], event="status", id=1, input_kind="chat") | MODE, hello=READY)
    with pytest.raises(api.TitanProtocolError):
        start(monkeypatch, route).status()
    malformed = line(READY)[:-2] + b',"chat_status":"ready"}\n'
    with pytest.raises(api.TitanProtocolError):
        wire.read_ready(malformed, "direct", chat_enabled=True)


@pytest.mark.parametrize("reason", ("cancelled", "deadline", "context_exceeded", "unsupported_system_role"))
def test_recovery(monkeypatch, reason):
    route = Route(old["error"](1, reason), dict(RESULT, id=2), hello=READY)
    with start(monkeypatch, route) as client:
        with pytest.raises(api.TitanRequestError, match=reason):
            client.generate("X", max_tokens=1, chat=True, system="A")
        assert client.generate("X", max_tokens=1, chat=True).input_kind == "chat"
        assert len(route.calls) == 2 and "system" not in route.calls[1]
    assert route.stops == [True]


@pytest.mark.parametrize("reason", ("transport_timeout", "worker_eof", "cancel_channel_error"))
def test_channel_stops_without_retry(monkeypatch, reason):
    route = Route(api.TitanProcessError(reason), hello=READY)
    with pytest.raises(api.TitanProcessError, match=reason):
        start(monkeypatch, route).generate("X", max_tokens=1, chat=True)
    assert len(route.calls) == 1 and route.stops == [False]


def test_retention_validated_independently(monkeypatch):
    hello = previous["READY"] | MODE | INFO
    stored = previous["stored"]() | MODE | {"input_kind": "chat"}
    hit = previous["replay"]() | MODE | {"input_kind": "chat"}
    for replay in (hit, dict(hit, generated_tokens=1)):
        route = Route(stored, replay, hello=hello)
        with previous["start"](monkeypatch, route, chat_enabled=True) as client:
            assert isinstance(client.ready.retention, api.DeltaAnswerReady)
            one = client.generate("X", chat=True, max_tokens=1)
            assert one.answer_state == "stored" and one.input_kind == "chat"
            if replay == hit:
                two = client.generate("X", chat=True, max_tokens=1)
                assert two.generator_calls == 0 and two.answer_state == "hit" and two.input_kind == "chat"
            else:
                with pytest.raises(api.TitanProtocolError):
                    client.generate("X", chat=True, max_tokens=1)
