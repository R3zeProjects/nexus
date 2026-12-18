"""Tests for dynamic output context, adaptive prefill batching, and auto-continuation."""
from __future__ import annotations

from pathlib import Path

from nexus_simple.dynamic_context import (
    needs_continuation,
    plan_dynamic_generation,
    plan_dynamic_ram_cap_mib,
    plan_memory_context_chars,
    plan_qwen4_batch,
)
from nexus_simple.native_engine import NativeConfig


def test_dynamic_generation_plan_adapts_by_task_and_context() -> None:
    mcq = plan_dynamic_generation(
        "What is O(1)?\nA) List\nB) Hash\nC) Tree\nD) Graph\nReply ANSWER: <letter>",
        context=2048,
    )
    math = plan_dynamic_generation(
        "Janet's ducks lay 16 eggs per day. How many dollars does she make? Solve step by step.",
        context=2048,
    )
    code = plan_dynamic_generation(
        "Write a Python function `def merge_intervals(intervals):` with full edge cases.",
        context=2048,
    )
    assert mcq.task_kind == "mcq_short"
    assert math.task_kind == "math_reasoning"
    assert code.task_kind == "code_generation"
    assert mcq.initial_tokens < math.initial_tokens <= code.max_total_tokens
    assert code.recommended_batch == 512 and code.recommended_ubatch == 256


def test_dynamic_memory_context_scales_with_window() -> None:
    small = plan_memory_context_chars("short question", context=1024, output_reserve_tokens=256)
    large = plan_memory_context_chars("short question", context=4096, output_reserve_tokens=256)
    assert large > small >= 600


def test_needs_continuation_detects_truncation() -> None:
    assert needs_continuation("```python\ndef f(x):\n    return x", "length", "code_generation") is True
    assert needs_continuation('{"city": "Kazan"', "length", "json_structured") is True
    assert needs_continuation("Step 1: 48 * 3/8 = 18", "length", "math_reasoning") is True
    assert needs_continuation("Step 1: 18.\nANSWER: 18", "stop", "math_reasoning") is False
    assert needs_continuation("Final complete sentence.", "stop", "general") is False


def test_qwen4_preset_uses_dynamic_prefill_batch(tmp_path: Path) -> None:
    exe = tmp_path / "worker.exe"
    model = tmp_path / "qwen4.gguf"
    exe.write_bytes(b"")
    model.write_bytes(b"")
    cfg = NativeConfig.for_qwen4_budget(exe, model, preset="balanced", context=2048)
    assert (cfg.batch, cfg.ubatch) == plan_qwen4_batch(2048) == (512, 256)
    cfg_small = NativeConfig.for_qwen4_budget(exe, model, preset="balanced", context=256)
    assert (cfg_small.batch, cfg_small.ubatch) == (256, 256)


def test_qwen4_preset_mtp_draft_bounds_and_vram_headroom(tmp_path: Path) -> None:
    import pytest

    exe = tmp_path / "worker.exe"
    model = tmp_path / "qwen4.gguf"
    cancel = tmp_path / "cancel.flag"
    exe.write_bytes(b"")
    model.write_bytes(b"")

    cfg_base = NativeConfig.for_qwen4_budget(exe, model, preset="balanced", context=2048)
    assert cfg_base.mtp_draft == 0
    assert cfg_base.gpu_mib == 2750
    assert "--mtp-draft" not in cfg_base.command(cancel)

    cfg_mtp = NativeConfig.for_qwen4_budget(exe, model, preset="balanced", context=2048, mtp_draft=2)
    assert cfg_mtp.mtp_draft == 2
    assert cfg_mtp.gpu_mib == 2950
    assert cfg_mtp.vk_local_mib >= 3456
    cmd = cfg_mtp.command(cancel)
    assert "--mtp-draft" in cmd and cmd[cmd.index("--mtp-draft") + 1] == "2"

    from unittest.mock import patch

    with patch("nexus_simple.native_metrics.nvidia", return_value=None):
        cfg_perf = NativeConfig.for_qwen4_budget(exe, model, preset="performance", context=2048, mtp_draft=2)
    assert cfg_perf.gpu_mib == 12200

    with patch("nexus_simple.native_metrics.nvidia", return_value={"free_mib": 14000}):
        cfg_perf_16k = NativeConfig.for_qwen4_budget(exe, model, preset="performance", context=16384, mtp_draft=2)
    assert cfg_perf_16k.gpu_mib < 11000
    assert (cfg_perf_16k.vk_local_mib - cfg_perf_16k.gpu_mib) >= 1500

    with pytest.raises(ValueError):
        NativeConfig.for_qwen4_budget(exe, model, preset="balanced", mtp_draft=9)


def test_dynamic_ram_cap_prevents_unbounded_chat_growth() -> None:
    assert plan_dynamic_ram_cap_mib(mode="ask", total_ram_mib=32768) == 2800
    assert 3072 <= plan_dynamic_ram_cap_mib(mode="chat", total_ram_mib=16384) <= 4096
    assert 3072 <= plan_dynamic_ram_cap_mib(mode="chat", total_ram_mib=32768) <= 4096


def test_memory_core_rarest_term_index_matches_and_invalidates() -> None:
    from nexus_simple.memory_core.session import Session
    from nexus_simple.memory_core.store import FactStore

    store = FactStore(capacity=1024)
    sess = Session(store, router=False)
    try:
        for i in range(64):
            sess.commit(f"service_{i}", "owner", f"team_{i}")
        r1 = sess.ask("who is owner of service_42?")
        assert r1.status == "read" and r1.fact is not None and r1.fact.value == "team_42"
        sess.commit("service_42", "owner", "team_updated", expected_revision=r1.fact.revision)
        r2 = sess.ask("who is owner of service_42?")
        assert r2.status == "read" and r2.fact is not None and r2.fact.value == "team_updated"
    finally:
        sess.close()
