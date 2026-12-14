"""S8 installed script: real v2 → v3 → v4 → v3 → v2. No model discovery or prompt logging."""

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
    CheckpointOptions,
    CheckpointState,
    PrefixPolicy,
    TitanRequestError,
    TitanSession,
)

TRAINED = "047bf46455a544931cff6fef14d7910154c56afbc23ab1c5e56a72e69912c04b"
IDS = (407, 261, 378, 432, 383, 286, 261, 376)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cold(options):
    with TitanSession(**options) as client:
        assert client.ready.protocol == "titan-session/2"
        answer = client.generate("Once", max_tokens=8)
        assert answer.token_ids == IDS and answer.prefix is None
        return answer


def v3(options):
    with TitanSession(**options, prefix_reuse=True) as client:
        assert client.ready.protocol == "titan-session/3"
        assert client.generate("Once", max_tokens=8).token_ids == IDS
        assert client.status().checkpoints is None


def verify(options):
    reference = cold(options)
    v3(options)
    prompt = "Once upon a time"
    fork = "Once upon a rabbit"
    force = PrefixPolicy(restore_only=True)
    config = CheckpointOptions(stride=2)
    with TitanSession(**options, prefix_reuse=True, checkpoints=config) as client:
        pid = client.pid
        assert client.ready.protocol == "titan-session/4" and client.ready.checkpoints == config
        index = client.ready.snapshot_index_bytes
        assert client.status().checkpoints == CheckpointState()
        first = client.generate(prompt, max_tokens=4)
        assert first.token_ids == (432, 383, 286, 261) and first.prefix.path == "cold"
        assert first.snapshot.checkpoints == CheckpointState(2, 7704, 4)
        assert first.prefix.captured == 2 and not first.prefix.skipped
        parts = []
        branch = client.generate(fork, max_tokens=4, prefix=force, on_bytes=parts.append)
        assert branch.token_ids == (395, 368, 302, 416) and branch.prefix.path == "checkpoint"
        assert branch.output == " named Benn" and b"".join(parts) == branch.output.encode()
        assert branch.prefix.reused_tokens == 4 and branch.prefix.forwarded_tokens == 8
        assert client.status().checkpoints == CheckpointState(3, 20544, 8)
        back = client.generate(prompt, max_tokens=4, prefix=force)
        assert back.token_ids == first.token_ids and back.output == first.output
        assert back.prefix.reused_tokens == 2 and back.prefix.path == "checkpoint"

        def cancel(_):
            assert client.cancel()

        for reason, kwargs in (("cancelled", {"on_bytes": cancel}), ("deadline", {"timeout_ms": 1})):
            try:
                client.generate(prompt, max_tokens=100, prefix=force, **kwargs)
            except TitanRequestError as error:
                assert error.code == reason
            else:
                raise AssertionError(reason)
            status = client.status()
            assert (
                client.pid == pid and status.checkpoints == CheckpointState() and not status.retained_tokens
            )
            again = client.generate(prompt, max_tokens=4, prefix=force)
            assert again.token_ids == first.token_ids and again.prefix.path == "cold"
        assert client.reset().checkpoints == CheckpointState()
    assert client.pid is None
    for headroom in (2567, 2568):
        cfg = CheckpointOptions(bytes=index + headroom, stride=2)
        with TitanSession(**options, prefix_reuse=True, checkpoints=cfg) as client:
            result = client.generate(prompt, max_tokens=4)
            fit = int(headroom == 2568)
            assert result.prefix.captured == fit and result.prefix.skipped == 2 - fit
            assert result.snapshot.checkpoints.bytes == 2568 * fit
            redo = client.generate(prompt, max_tokens=4, prefix=force)
            assert redo.token_ids == first.token_ids and redo.prefix.reused_tokens == 2 * fit
    v3(options)
    assert cold(options) == reference
    print(
        json.dumps(
            {
                "profile": options["profile"],
                "checkpoint": "PASS",
                "restored": [4, 2],
                "snapshot_index": index,
                "smallest_payload": 2568,
                "route": ["v2", "v3", "v4", "v3", "v2"],
            },
            sort_keys=True,
        )
    )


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
