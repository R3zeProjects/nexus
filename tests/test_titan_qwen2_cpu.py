"""Public one-shot interface. Actual worker and clean wheel: tests/qwen2_cpu_linux_gate.py."""

from __future__ import annotations

import os
import sys
from contextlib import ExitStack

import pytest

from nexus_simple import qwen2_cpu as api
from nexus_simple import standalone as session

PATHS = {"worker": "/HIDDEN/worker", "model": "/HIDDEN/model"}


@pytest.mark.parametrize(
    "key,high",
    [
        ("timeout_ms", 86400000),
        ("window_bytes", 64 << 20),
        ("work_bytes", 1 << 30),
        ("weight_bytes", 1 << 40),
    ],
)
def test_limits(key, high):
    assert getattr(api.Qwen2CPU(**PATHS, **{key: high}), key) == high
    for bad in (None, True, 1.0, "1", -1, 0, high + 1):
        with pytest.raises(ValueError, match=key):
            api.Qwen2CPU(**PATHS, **{key: bad})


def test_pin():
    for bad in (True, 1, "A" * 64, "", "0" * 63, "0" * 65, "1" * 64 + "\n"):
        with pytest.raises(ValueError, match="SHA-256"):
            api.Qwen2CPU(**PATHS, sha256=bad)
    assert "HIDDEN" not in repr(api.Qwen2CPU(**PATHS))


def test_validation_precedes_launch(monkeypatch):
    def fail(*_args):
        pytest.fail("worker should not have started")

    monkeypatch.setattr(api, "_once", fail)
    client = api.Qwen2CPU(**PATHS)
    for prompt in ("", "HIDDEN\udc00", b"a", False, "а" * 32769, "a" * 65537):
        with pytest.raises(ValueError, match="^invalid prompt$"):
            client.generate(prompt)
    for key, invalid in (
        ("max_tokens", (None, 0, True, "1", 1.0, 257)),
        ("stop", (0, None, "auto")),
        ("output", (1, "hex")),
    ):
        for value in invalid:
            with pytest.raises(ValueError, match=key):
                client.generate("HIDDEN", **{key: value})


def test_one_exact_request_no_retry(monkeypatch):
    calls = []

    def fail(_spec, data, steps, stop, output, _deadline):
        calls.append((data, steps, stop, output))
        return b'{"event":"error","reason":"invalid_output_utf8"}\n', 6, "1" * 64

    monkeypatch.setattr(api, "_once", fail)
    client = api.Qwen2CPU(**PATHS)
    prompt = "Ж\n\0<|im_end|>"
    with pytest.raises(session.TitanRequestError, match="^invalid_output_utf8$"):
        client.generate(prompt)
    with pytest.raises(session.TitanRequestError):
        client.generate("а" * 32768, max_tokens=256, stop="length", output="bytes")
    assert calls == [(prompt.encode(), 16, "eos", "text"), (("а" * 32768).encode(), 256, "length", "bytes")]


def test_platform(monkeypatch):
    monkeypatch.setattr(api.sys, "platform", "win32")
    with pytest.raises(session.TitanProcessError, match="unsupported_platform"):
        api.Qwen2CPU(**PATHS).generate("abc")


@pytest.mark.skipif(sys.platform != "linux", reason="Linux poll")
@pytest.mark.parametrize("extra", ["joined", "late", "timeout", "none", "oversize"])
def test_one_frame(extra):
    with ExitStack() as stack:
        source, feed = os.pipe()
        sink, target = os.pipe()
        for fd in (source, sink, target):
            stack.callback(os.close, fd)
        pipes = api.io.Pipes(source, target)
        try:
            if extra == "oversize":
                os.write(feed, b"abcd\n")
                with pytest.raises(session.TitanProtocolError, match="frame_too_large"):
                    pipes.receive(api.io.after(1000), limit=3)
                return
            os.write(feed, b"abc\n!" if extra == "joined" else b"abc\n")
            assert pipes.receive(api.io.after(1000), limit=3) == b"abc\n"
            if extra == "timeout":
                with pytest.raises(session.TitanProcessError, match="transport_timeout"):
                    pipes.expect_eof(api.io.after(5))
                return
            if extra == "late":
                os.write(feed, b"!")
        finally:
            os.close(feed)
        if extra == "none":
            pipes.expect_eof(api.io.after(1000))
        else:
            with pytest.raises(session.TitanProtocolError, match="unsolicited_output"):
                pipes.expect_eof(api.io.after(1000))
