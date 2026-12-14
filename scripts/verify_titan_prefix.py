"""S7 installed script: real v2 → private v3 → v2. No model discovery or prompt logging."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path

import nexus_simple
from nexus_simple.standalone import PrefixPolicy, TitanRequestError, TitanSession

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


def verify(options):
    reference = cold(options)
    with TitanSession(**options, prefix_reuse=True) as client:
        assert client.ready.protocol == "titan-session/3"
        pid = client.pid
        assert client.status().retained_tokens == 0
        first = client.generate("Once", max_tokens=8)
        assert first.token_ids == IDS and first.output == reference.output and first.prefix.path == "cold"
        assert first.snapshot.retained_tokens == 9 and first.snapshot.retained_kv_bytes == 11520
        limit = first.kv_bytes + first.workspace_bound_bytes + client.ready.prefix_index_bytes
        parts = []
        second = client.generate("Once upon a time", max_tokens=4, on_bytes=parts.append)
        assert second.output == ", there was a" and b"".join(parts).decode() == second.output
        assert second.token_ids == (432, 383, 286, 261) and second.prefix.path == "kv_prefix"
        assert second.prefix.reused_tokens == 4 and second.prefix.prompt_tokens_evaluated == 1
        assert second.prefix.forwarded_tokens == 4
        assert client.status().retained_kv_bytes == 10240

        def stop(_):
            assert client.cancel()

        for reason, kwargs in (("cancelled", {"on_bytes": stop}), ("deadline", {"timeout_ms": 1})):
            try:
                client.generate("Once", max_tokens=100, **kwargs)
            except TitanRequestError as err:
                assert err.code == reason
            else:
                raise AssertionError(reason)
            assert client.pid == pid and client.status().retained_tokens == 0
            answer = client.generate("Once", max_tokens=8)
            assert answer.prefix.reused_tokens == 0 and answer.token_ids == IDS
        assert client.generate("Once", prefix=PrefixPolicy(reset=True), max_tokens=8).prefix.path == "cold"
        assert client.generate("Once", prefix=PrefixPolicy(reuse=False), max_tokens=8).prefix.path == "cold"
        assert client.status().retained_tokens == 0 and client.pid == pid
        assert client.generate("Once", max_tokens=8).prefix.path == "cold"
        assert client.reset().epoch == 1 and client.status().retained_tokens == 0
    assert client.pid is None

    with TitanSession(**options, prefix_reuse=True, session_bytes=limit) as tight:
        assert tight.ready.session_bytes == limit
        assert tight.generate("Once", max_tokens=8).token_ids == IDS
        try:
            tight.generate("Once", max_tokens=9)
        except TitanRequestError as err:
            assert err.code == "budget_exhausted"
        else:
            raise AssertionError("over-budget execution")
        assert tight.status().retained_kv_bytes == 0
        assert tight.generate("Once", max_tokens=8).token_ids == IDS

    assert cold(options) == reference
    print(
        json.dumps(
            {
                "profile": options["profile"],
                "prefix": "PASS",
                "actual_limit": limit,
                "route": ["v2", "v3", "v2"],
                "extended": 4,
                "recomputed_input": 1,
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
