"""Float-only admission and the real CPU graph. No low-bit inference needed."""

import os
from dataclasses import replace
from pathlib import Path

import pytest

from nexus_simple import EngineError, NativeConfig, NexusSession


def test_fp_options():
    c = NativeConfig.for_model("engine", "float.gguf", float_only=True)
    assert c.k_cache == c.v_cache == "f32"
    assert c.lower_pressure().float_only
    assert "--float-only" in c.command(Path("cancel"))
    assert "--fp-lane" in replace(c, fp_lane="fused").command(Path("cancel"))
    for bad in [{"fp_lane": "guess"}, {"k_cache": "q8_0"}, {"v_cache": "q4_0"}]:
        with pytest.raises(ValueError):
            replace(c, **bad)


def test_refuse_lowbit_before_model_load():
    old, worker = os.getenv("NEXUS_OLD_GGUF"), os.getenv("NEXUS_ENGINE")
    if not old or not worker:
        pytest.skip("supply a low-bit GGUF only to test refusal during metadata inspection")
    cfg = NativeConfig.for_model(worker, old, float_only=True)
    with pytest.raises(EngineError, match="requires_native_f16_or_f32_weights"):
        cfg.diagnose()
    with NexusSession(cfg) as s, pytest.raises(EngineError, match="requires_native_f16_or_f32_weights"):
        s.start()


def test_shared_rows_and_delta():
    model, worker = os.getenv("NEXUS_FLOAT_GGUF"), os.getenv("NEXUS_ENGINE")
    if not model or not worker:
        pytest.skip("use an original Qwen2.5/SmolLM2 FP16 fixture")
    cfg = NativeConfig.for_model(
        worker,
        model,
        threads=4,
        threads_batch=4,
        float_only=True,
        telemetry=False,
        context=512,
        answers_mib=0,
        snapshots_mib=64,
        slots=4,
        checkpoint_decode=True,
        stride=8,
        snapshot_codec="delta",
    )
    expected = None
    profile = cfg.diagnose()
    assert profile["metadata"]["fp16_or_fp32_only"]
    assert not profile["metadata"]["quantized"] and profile["metadata"]["f16_matrices"]
    options = ["stock", "fused", "prefetch", "auto"] if profile["fp_rows_per_tile"] else ["stock", "auto"]
    for lane in options:
        with NexusSession(replace(cfg, fp_lane=lane, profile_cpu=True)) as session:
            info = session.start()
            assert info["requested_k_cache"] == info["requested_v_cache"] == "f32" and info["float_only"]
            row = session.generate(
                "Write a short story about a blue lighthouse in the mountains.",
                max_tokens=32,
                chat=profile["metadata"]["chat_template"],
                reset=True,
                cache=False,
            )
            assert row["path"] == "cold" and row["reused_tokens"] == 0
            assert row["snapshots"] >= 2
            audit = session.audit_snapshots()
            assert (
                audit["verified"] == row["snapshots"]
                and audit["verified_bytes"] == row["snapshot_full_raw_bytes"]
            )
            ids = row["token_ids"]
            if expected is None:
                expected = ids
            assert ids == expected
            status = session.status()
            trace = status["cpu_profile"]["decode"]
            assert trace and trace["dropped"] == 0
            assert trace["graphs"] >= len(ids) - 1
            assert len(trace["lanes"]) == 4 and trace["matvec"]["f16"]["calls"] > 0
            assert all(x["calls"] > 0 for x in trace["lanes"])
            selected = info["fp_lane"] != "stock"
            assert (status["fp_lane_calls"] > 0) == selected
            assert (trace["matvec"]["f16"]["pipeline_calls"] > 0) == selected
