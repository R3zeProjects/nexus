"""S11 installed smoke: CPU v6 → v7 → v6. No role transcript or model discovery."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

import nexus_simple
from nexus_simple.standalone import (
    AnswerOptions,
    AnswerPolicy,
    AnswerState,
    ChatReady,
    CheckpointOptions,
    TitanRequestError,
    TitanSession,
    TurnGeneration,
)

TRAINED = "047bf46455a544931cff6fef14d7910154c56afbc23ab1c5e56a72e69912c04b"
NAMED = "caee4ea3d934a18bfaa26adc9835c8314a6f373c6007aecb61c38e1f54d7430b"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy_fixture(source, target):
    # Fixed tiny fixture only. Add the literal name and an inert alignment field;
    # leave every original descriptor, offset and tensor payload byte untouched.
    data = source.read_bytes()
    assert hashlib.sha256(data).hexdigest() == TRAINED and not target.exists()

    def string(value):
        return struct.pack("<Q", len(value)) + value

    def field(name, value):
        return string(name) + struct.pack("<I", 8) + string(value)

    name = b"titan.tests.padding"
    pair = field(b"tokenizer.chat_template", b"chatml")
    add = pair + field(name, b" " * (-(len(pair) + len(field(name, b""))) % 32))
    count = struct.unpack_from("<Q", data, 16)[0]
    image = data[:16] + struct.pack("<Q", count + 2) + add + data[24:]
    assert (
        len(add) % 32 == 0
        and image[24 + len(add) :] == data[24:]
        and hashlib.sha256(image).hexdigest() == NAMED
    )
    with target.open("xb") as fp:
        fp.write(image)


def previous(options):
    with TitanSession(**options, prefix_reuse=True, answers=AnswerOptions(bytes=8 << 20)) as old:
        assert old.ready.protocol == "titan-session/6"
        for tag in ("stored", "hit"):
            row = old.generate("Once upon a time", max_tokens=4)
            assert row.token_ids == (432, 383, 286, 261) and row.answer_state == tag
    assert old.pid is None


def run(client, system="SYSTEM", **kwargs):
    return client.generate("USER", chat=True, system=system, max_tokens=3, **kwargs)


def verify(options):
    previous(options)
    with TitanSession(**options, chat_enabled=True) as plain:
        assert plain.ready.chat_status == "missing" and plain.ready.chat_template is None
        try:
            run(plain)
        except TitanRequestError as error:
            assert error.code == "missing_chat_template"
        else:
            raise AssertionError("hidden plain fallback")
        result = plain.generate("Once upon a time", max_tokens=4)
        assert result.input_kind == "plain" and result.token_ids == (432, 383, 286, 261)
    assert plain.pid is None
    with tempfile.TemporaryDirectory() as folder:
        target = Path(folder) / "named fixture.gguf"
        copy_fixture(options["model"], target)
        parameters = options | {"model": target, "chat_enabled": True}
        for mode in ("plain_state", "prefix", "raw", "delta", "answers", "saved_raw", "saved_delta"):
            cache = mode.startswith("saved") or mode == "answers"
            journal = mode.rsplit("_", 1)[-1]
            cfg = CheckpointOptions(stride=8, codec=journal) if journal in {"raw", "delta"} else None
            with TitanSession(
                **parameters,
                prefix_reuse=mode != "plain_state",
                checkpoints=cfg,
                answers=AnswerOptions(bytes=8 << 20) if cache else None,
            ) as client:
                pid = client.pid
                ready = client.ready
                assert isinstance(ready, ChatReady) and ready.protocol == "titan-session/7"
                assert ready.chat_status == "ready" and ready.chat_template == "chatml"
                assert ready.initial == client.status() and pid is not None
                parts = []
                first = run(client, on_bytes=parts.append)
                assert isinstance(first, TurnGeneration) and first.input_kind == "chat"
                assert (
                    first.output == '"He' and first.token_ids == (436, 440, 411) and first.input_tokens == 73
                )
                assert first.generator_calls == 1 and b"".join(parts) == first.output.encode()
                repeat = run(client)
                assert repeat.token_ids == first.token_ids and (repeat.answer_state == "hit") == cache
                assert repeat.generator_calls == int(not cache)
                if not cache and mode != "plain_state":
                    assert repeat.prefix.reused_tokens > 0
                alternate = run(client, system="OTHERX")
                assert alternate.generator_calls == 1 and alternate.input_kind == "chat"
                assert run(client, system="").input_tokens == 44
                if cache:
                    assert run(client, answers=AnswerPolicy(namespace="B")).answer_state == "stored"
                    assert run(client, answers=AnswerPolicy(namespace="B")).answer_state == "hit"
                if journal == "delta":
                    before = client.status()
                    audited = client.audit_snapshots()
                    assert audited.verified > 0 and client.status() == before
                try:
                    run(client, system="X" * 128)
                except TitanRequestError as error:
                    assert error.code == "context_exceeded"
                else:
                    raise AssertionError("silent truncation")
                assert client.status().retained_tokens == 0 and run(client).generator_calls == 1
                if mode == "saved_delta":

                    def cancel(_):
                        assert client.cancel()

                    for reason, kwargs in (
                        ("cancelled", {"on_bytes": cancel}),
                        ("deadline", {"timeout_ms": 1}),
                    ):
                        try:
                            client.generate("X", chat=True, max_tokens=80, **kwargs)
                        except TitanRequestError as error:
                            assert error.code == reason
                        else:
                            raise AssertionError(reason)
                        assert (
                            client.status().answers == AnswerState() and client.status().retained_tokens == 0
                        )
                        assert run(client).answer_state == "stored" and client.pid == pid
                assert client.reset().completed == 0 and client.pid == pid
            assert client.pid is None and digest(target) == NAMED
        print(
            json.dumps(
                {
                    "profile": options["profile"],
                    "chat": "PASS",
                    "route": ["v6", "v7", "v6"],
                    "model": NAMED,
                    "combinations": 7,
                    "input_tokens": 73,
                    "token_ids": [436, 440, 411],
                    "cancel_next": "PASS",
                    "deadline_next": "PASS",
                },
                sort_keys=True,
            )
        )
    previous(options)


def main():
    if not (__debug__ and sys.flags.isolated and sys.platform == "linux" and "PYTHONPATH" not in os.environ):
        raise RuntimeError("requires an isolated Linux python -I outside the checkout without PYTHONPATH")
    root = Path(__file__).resolve().parents[1]
    assert not Path.cwd().resolve().is_relative_to(root)
    assert Path(nexus_simple.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    assert args.worker.is_absolute() and args.model.is_absolute()
    assert digest(args.model) == TRAINED and digest(args.worker) == args.sha256
    assert version("nexus_simple") == nexus_simple.__version__
    for mode in ("direct", "staged"):
        verify({"worker": args.worker, "model": args.model, "sha256": args.sha256, "profile": mode})
    assert digest(args.model) == TRAINED and digest(args.worker) == args.sha256
    assert "nexus_simple.native_engine" not in sys.modules
    print(json.dumps({"version": nexus_simple.__version__, "worker": args.sha256, "model": TRAINED}))


if __name__ == "__main__":
    main()
