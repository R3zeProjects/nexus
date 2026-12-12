"""Only the adapter/protocol contract; the native suite verifies the actual GGUF vocabulary."""

import os
from pathlib import Path

import pytest

from nexus_simple import EngineError, NativeConfig, NexusSession


def test_effort_validation_precedes_worker_start():
    cfg = NativeConfig(Path("unused"), Path("unused"), telemetry=False)
    with NexusSession(cfg) as s:
        for chat, effort in ((False, "off"), (True, "unknown"), (True, 1)):
            with pytest.raises(ValueError, match="reasoning_effort"):
                s.generate("Test", chat=chat, reasoning_effort=effort)
        assert s.pid is None


def test_effort_wire_payload(monkeypatch):
    cfg = NativeConfig(Path("unused"), Path("unused"), telemetry=False)
    with NexusSession(cfg) as s:
        monkeypatch.setattr(s, "_send", lambda data, callback: data)
        assert "reasoning_effort" not in s.generate("Test", chat=True)
        for effort in ("high", "off", "low", "xhigh"):
            r = s.generate("Test", chat=True, system="Be brief.", reasoning_effort=effort)
            assert r["reasoning_effort"] == effort and r["chat"] and r["system"] == "Be brief."


def test_effort_refused_by_unrelated_worker():
    if not os.getenv("NEXUS_ENGINE") or not os.getenv("NEXUS_GGUF"):
        pytest.skip("set NEXUS_ENGINE and NEXUS_GGUF for the Qwen2.5 compatibility test")
    cfg = NativeConfig.for_model(
        os.environ["NEXUS_ENGINE"], os.environ["NEXUS_GGUF"], weight_only="fused", telemetry=False
    )
    with NexusSession(cfg) as s:
        s.start()
        if s.ready.get("qwen4_text_v1"):
            pytest.skip("Qwen4 model supplied instead of the Qwen2.5 compatibility fixture")
        with pytest.raises(EngineError, match="reasoning_effort_requires_qwen4_chat"):
            s.generate("Test", chat=True, reasoning_effort="off")
        assert s.status()["calls"] == 0
