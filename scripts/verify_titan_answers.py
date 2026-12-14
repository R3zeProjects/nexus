"""S10 installed script: real v5 → v6 → v5. No model discovery or prompt logging."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path

import nexus_simple
from nexus_simple.standalone import (
    AnswerOptions,
    AnswerPolicy,
    AnswerState,
    CheckpointOptions,
    PrefixPolicy,
    TitanRequestError,
    TitanSession,
)

TRAINED = "047bf46455a544931cff6fef14d7910154c56afbc23ab1c5e56a72e69912c04b"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


PROMPT = "Once upon a time"
EXPECTED = (432, 383, 286, 261)


def previous(options):
    with TitanSession(**options, prefix_reuse=True, checkpoints=CheckpointOptions(codec="delta")) as client:
        assert client.ready.protocol == "titan-session/5"
        for _ in range(2):
            result = client.generate(PROMPT, max_tokens=4)
            assert (
                result.token_ids == EXPECTED and result.generator_calls == 1 and result.answer_state is None
            )
        assert client.status().answers is None


def verify(options):
    previous(options)
    for codec in ("none", "raw", "delta"):
        cfg = None if codec == "none" else CheckpointOptions(stride=2, codec=codec)
        with TitanSession(
            **options, prefix_reuse=True, checkpoints=cfg, answers=AnswerOptions(bytes=8192)
        ) as client:
            assert client.ready.protocol == "titan-session/6"
            pid = client.pid
            assert pid is not None and client.status().answers == AnswerState()
            baseline = client.generate(PROMPT, max_tokens=4)
            assert baseline.answer_state == "stored" and baseline.token_ids == EXPECTED
            assert baseline.snapshot.answers == AnswerState(1, 49, 49)
            if codec == "delta":
                assert client.audit_snapshots().verified == 2
            parts = []
            hit = client.generate(PROMPT, max_tokens=4, on_bytes=parts.append)
            assert hit.answer_state == "hit" and hit.generated_tokens == hit.generator_calls == 0
            assert hit.prefix.path == "answer_cache" and not hit.prefix.reused_tokens
            assert parts == [baseline.output.encode()] and hit.token_ids == EXPECTED
            assert hit.snapshot.answers == baseline.snapshot.answers
            assert hit.snapshot.checkpoints == baseline.snapshot.checkpoints
            live = client.generate(PROMPT, max_tokens=4, answers=AnswerPolicy(cache=False))
            assert (
                live.answer_state == "bypassed"
                and live.prefix.reused_tokens > 0
                and live.generator_calls == 1
            )
            again = client.generate(PROMPT, max_tokens=4, prefix=PrefixPolicy(reuse=False))
            assert again.prefix.path == "cold" and not again.snapshot.retained_tokens
            assert client.generate(PROMPT, max_tokens=4).answer_state == "hit"
            for name in ("A", "Я" * 128, "A", ""):
                space = AnswerPolicy(namespace=name)
                fresh = client.generate(PROMPT, max_tokens=4, answers=space)
                assert fresh.answer_state == "stored" and fresh.prefix.path == "cold"
                assert client.generate(PROMPT, max_tokens=4, answers=space).answer_state == "hit"

            def cancel(_):
                assert client.cancel()

            for reason, kwargs in (("cancelled", {"on_bytes": cancel}), ("deadline", {"timeout_ms": 1})):
                try:
                    client.generate(PROMPT, max_tokens=100, **kwargs)
                except TitanRequestError as error:
                    assert error.code == reason
                else:
                    raise AssertionError(reason)
                assert client.status().answers == AnswerState() and not client.status().retained_tokens
                next_one = client.generate(PROMPT, max_tokens=4)
                assert (
                    next_one.answer_state == "stored" and next_one.token_ids == EXPECTED and client.pid == pid
                )
            assert client.reset().answers == AnswerState()
            assert client.generate(PROMPT, max_tokens=4).answer_state == "stored"
            print(
                json.dumps(
                    {
                        "profile": options["profile"],
                        "codec": codec,
                        "answer_index_bytes": client.ready.answer_index_bytes,
                        "answer_bytes": baseline.snapshot.answers.bytes,
                        "generator_calls_on_hit": hit.generator_calls,
                        "namespace": "PASS",
                        "cancel_next": "PASS",
                        "deadline_next": "PASS",
                    }
                )
            )
        assert client.pid is None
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
