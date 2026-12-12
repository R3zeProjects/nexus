"""Greedy parity and accepted/rejected target-model rows, not prefix-cache equivalence."""

import os
from dataclasses import replace
from pathlib import Path

import pytest

from nexus_simple import EngineError, NativeConfig, NexusSession


@pytest.fixture
def cfg():
    if not os.getenv("NEXUS_ENGINE") or not os.getenv("NEXUS_GGUF"):
        pytest.skip("set NEXUS_ENGINE and NEXUS_GGUF to the documented Qwen2.5 test fixture")
    return NativeConfig(
        Path(os.environ["NEXUS_ENGINE"]),
        Path(os.environ["NEXUS_GGUF"]),
        context=512,
        threads=3,
        threads_batch=3,
        reuse=False,
        telemetry=False,
    )


def test_bad_windows():
    c = NativeConfig(Path("test"), Path("sample"))
    for opts in (
        {"verify_window": 32},
        {"verify_window": 8, "ubatch": 8},
        {"verify_window": 7, "checkpoint_decode": True},
        {"draft_min": 0},
        {"vk_tile_head": True},
    ):
        with pytest.raises(ValueError):
            replace(c, **opts)


def test_retry_retains_legal_windows():
    c = NativeConfig(Path("test"), Path("sample"), verify_window=31)
    for _ in range(6):
        c = c.lower_pressure()
        assert c.verify_window < c.ubatch
    assert c.verify_window == 0


@pytest.mark.parametrize("top,window", [(True, 0), (False, 7), (True, 7)])
def test_verified_cold_tokens(cfg, top, window):
    with (
        NexusSession(cfg) as scalar,
        NexusSession(replace(cfg, graph_top1=top, verify_window=window, draft_min=3)) as fast,
    ):
        for i, (prompt, chat, length) in enumerate(
            [
                ("red green blue red green blue red green blue red green blue red green blue", False, 32),
                (
                    "Write a list of ten reasons for walking to school, with brief explanations for each.",
                    True,
                    48,
                ),
                ("Reply with the single word Ready.", True, 8),
            ]
        ):
            baseline = scalar.generate(prompt, max_tokens=length, chat=chat, cache=False, reuse=False)
            chunks = []
            r = fast.generate(
                prompt, max_tokens=length, chat=chat, cache=False, reuse=False, on_token=chunks.append
            )
            assert baseline["token_ids"] == r["token_ids"]
            assert baseline["finish_reason"] == r["finish_reason"]
            assert baseline["output"] == r["output"] == "".join(chunks)
            assert r["path"] == "cold" and r["generator_calls"] == 1 and not r["reused_tokens"]
            assert r["accepted_draft_tokens"] + r["rejected_draft_tokens"] == r["draft_tokens"]
            assert r["evaluated_decode_rows"] == r["decode_forward_calls"] + r["draft_tokens"]
            if window and i == 0:
                assert r["accepted_draft_tokens"] > 0 and r["decode_forward_calls"] < length - 1
            if window and i == 1:
                assert r["rejected_draft_tokens"] > 0
        assert fast.ready["host_output_bytes_per_row"] == (
            4 if top else scalar.ready["host_output_bytes_per_row"]
        )
        info = fast.status()
        assert bool(info["graph_top1_rows"]) == top
        assert info["graph_top1_gpu_rows"] == 0 and info["hits"] == 0


def test_long_prefix_after_verification(cfg):
    text = "red green blue " * 20
    with NexusSession(replace(cfg, graph_top1=True, verify_window=7, reuse=True, draft_min=3)) as s:
        s.generate(text, max_tokens=22, cache=False)
        warm = s.generate(text + "red green blue", max_tokens=14, cache=False)
        cold = s.generate(text + "red green blue", max_tokens=14, cache=False, reuse=False)
        assert warm["reused_tokens"] > 0 and warm["token_ids"] == cold["token_ids"]
        with pytest.raises(EngineError, match="deadline"):
            s.generate(text * 4, max_tokens=80, timeout=0.001, reuse=False, cache=False)
        assert s.generate(text, max_tokens=1, cache=False)["generated_tokens"] == 1


def test_compact_output_and_delta(cfg):
    c = replace(
        cfg,
        graph_top1=True,
        snapshot_codec="delta",
        snapshots_mib=64,
        slots=8,
        stride=8,
        checkpoint_decode=True,
        reuse=True,
    )
    with NexusSession(c) as s:
        r = s.generate(
            "Tell a story about a lighthouse and a boat.", chat=True, max_tokens=40, reset=True, cache=False
        )
        audit = s.audit_snapshots()
        assert r["snapshots"] == audit["verified"] >= 2
        assert r["snapshot_full_raw_bytes"] == audit["verified_bytes"]
        assert s.status()["graph_top1_rows"] > 0
