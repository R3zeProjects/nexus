"""Lossless archive tests. Live cases require the Qwen2.5 0.5B CPU test fixture."""

import os
from dataclasses import replace
from pathlib import Path

import pytest

from nexus_simple import NativeConfig, NexusSession


def test_delta_cli():
    raw = NativeConfig(Path("nx"), Path("test.gguf"), telemetry=False)
    assert "--snapshot-codec" not in raw.command("stop")
    delta = replace(raw, snapshot_codec="delta", checkpoint_decode=True, stride=1, slots=4096)
    args = delta.command("stop")
    assert args[args.index("--snapshot-codec") + 1] == "delta" and "--checkpoint-decode" in args
    for changes in ({"snapshot_codec": "lossy"}, {"stride": 0}, {"slots": 8193}):
        with pytest.raises(ValueError):
            replace(delta, **changes)
    with pytest.raises(ValueError):
        replace(raw, slots=65)
    with NexusSession(raw) as session, pytest.raises(ValueError):
        session.audit_snapshots()


@pytest.mark.parametrize("stride", [1, 16])
def test_delta_model(stride):
    if not os.getenv("NEXUS_ENGINE") or not os.getenv("NEXUS_GGUF"):
        pytest.skip("set NEXUS_ENGINE and NEXUS_GGUF to the Qwen2.5 fixture")
    cfg = NativeConfig(
        Path(os.environ["NEXUS_ENGINE"]),
        Path(os.environ["NEXUS_GGUF"]),
        context=512,
        snapshot_codec="delta",
        snapshots_mib=16,
        slots=256,
        stride=stride,
        checkpoint_decode=True,
        answers_mib=0,
        telemetry=False,
    )
    text = (
        "Explain how decoder attention can use a previous context without changing earlier token positions. "
    )
    with NexusSession(cfg) as session:
        first = session.generate(text + "Use a numbered list.", max_tokens=16, cache=False)
        audit = session.audit_snapshots()
        assert 1 < first["snapshots"] == audit["verified"]
        assert first["snapshot_full_raw_bytes"] == audit["verified_bytes"]
        assert 0 < first["snapshot_bytes"] < first["snapshot_full_raw_bytes"]
        assert first["snapshot_bytes"] <= cfg.snapshots_mib << 20
        assert first["checkpoint_decode_ms"] > 0
        prompt = text + "Use British spelling."
        restored = session.generate(prompt, cache=False, max_tokens=12, restore_only=True)
        assert restored["path"] == "checkpoint" and restored["reused_tokens"] > 0
        cold = session.generate(prompt, cache=False, max_tokens=12, reset=True)
        assert restored["token_ids"] == cold["token_ids"]
        miss = session.generate(prompt, cache=False, max_tokens=12, namespace="separate", restore_only=True)
        assert miss["path"] == "cold" and miss["reused_tokens"] == 0
        assert session.reset()["snapshots"] == 0
        assert session.audit_snapshots()["verified_bytes"] == 0
