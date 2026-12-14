"""S9 installed script: real v4 → v5 → v4. No model discovery or prompt logging."""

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
    SnapshotAudit,
    TitanRequestError,
    TitanSession,
)

TRAINED = "047bf46455a544931cff6fef14d7910154c56afbc23ab1c5e56a72e69912c04b"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def raw(options):
    with TitanSession(**options, prefix_reuse=True, checkpoints=CheckpointOptions(stride=2)) as client:
        assert client.ready.protocol == "titan-session/4"
        try:
            client.audit_snapshots()
        except ValueError:
            pass
        else:
            raise AssertionError("v4 must not audit delta state")
        reply = client.generate("Once upon a time", max_tokens=4)
        assert reply.snapshot.checkpoints == CheckpointState(2, 7704, 4)
        return reply.token_ids


def audited(client, count, logical, latest, increment):
    before = client.status()
    report = client.audit_snapshots()
    assert isinstance(report, SnapshotAudit)
    assert report.snapshot == before == client.status()
    assert report.verified == count and report.verified_bytes == logical and report.latest_bytes == latest
    assert report.increment_bytes == increment and report.scratch_bytes == 0


def verify(options):
    reference = raw(options)
    prompt = "Once upon a time"
    force = PrefixPolicy(restore_only=True)
    config = CheckpointOptions(stride=2, codec="delta")
    with TitanSession(**options, prefix_reuse=True, checkpoints=config) as client:
        pid = client.pid
        assert client.ready.protocol == "titan-session/5" and client.ready.checkpoints == config
        index = client.ready.snapshot_index_bytes
        audited(client, 0, 0, 0, 0)
        first = client.generate(prompt, max_tokens=4)
        assert first.token_ids == reference == (432, 383, 286, 261)
        assert first.snapshot.checkpoints == CheckpointState(2, 5888, 4) and first.prefix.path == "cold"
        audited(client, 2, 7704, 5136, 2584)
        parts = []
        fork = "Once upon a rabbit"
        branch = client.generate(fork, max_tokens=4, prefix=force, on_bytes=parts.append)
        assert branch.token_ids == (395, 368, 302, 416) and branch.output == " named Benn"
        assert b"".join(parts) == branch.output.encode()
        assert branch.prefix.reused_tokens == 4 and branch.prefix.path == "checkpoint"
        assert branch.snapshot.checkpoints == CheckpointState(3, 11008, 8)
        audited(client, 3, 20544, 10272, 2584)
        back = client.generate(prompt, max_tokens=4, prefix=force)
        assert back.token_ids == reference and back.prefix.reused_tokens == 2 and back.prefix.skipped == 1
        short = client.generate("Once upon", max_tokens=1, prefix=force)
        assert short.token_ids == (261,) and short.snapshot.retained_tokens == 3
        audited(client, 3, 20544, 10272, 2584)
        replay = client.generate(fork, max_tokens=4, prefix=force)
        assert replay.token_ids == branch.token_ids and replay.prefix.reused_tokens == 8

        def cancel(_):
            assert client.cancel()

        for reason, kwargs in (("cancelled", {"on_bytes": cancel}), ("deadline", {"timeout_ms": 1})):
            try:
                client.generate(prompt, max_tokens=100, prefix=force, **kwargs)
            except TitanRequestError as error:
                assert error.code == reason
            else:
                raise AssertionError(reason)
            assert client.pid == pid and not client.status().retained_tokens
            audited(client, 0, 0, 0, 0)
            again = client.generate(prompt, max_tokens=4, prefix=force)
            assert again.token_ids == reference and again.prefix.path == "cold"
        client.reset()
        audited(client, 0, 0, 0, 0)
    assert client.pid is None
    for room in (3327, 3328):
        cfg = CheckpointOptions(bytes=index + room, stride=2, codec="delta")
        with TitanSession(**options, prefix_reuse=True, checkpoints=cfg) as client:
            first = client.generate(prompt, max_tokens=4)
            fit = int(room == 3328)
            assert first.prefix.captured == fit and first.prefix.skipped == 2 - fit
            assert first.snapshot.checkpoints.bytes == fit * 3328
            audited(client, fit, fit * 2568, fit * 2568, 0)
            retry = client.generate(prompt, max_tokens=4, prefix=force)
            assert retry.prefix.reused_tokens == 2 * fit and retry.token_ids == reference
    assert raw(options) == reference
    print(
        json.dumps(
            {
                "profile": options["profile"],
                "delta": "PASS",
                "restored": [4, 2, 8],
                "snapshot_index": index,
                "smallest_payload": 3328,
                "route": ["v4", "v5", "v4"],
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
