"""Preserve original GGUF codes. No generation via the compatibility Q8 input path."""

import json
import os
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from nexus_simple import EngineError, NativeConfig, NexusSession
from nexus_simple.verify_rewrite import sha256


def test_native_weight_contract():
    c = NativeConfig.for_model("worker", "original.gguf", weight_only="fused")
    assert not c.repack and c.k_cache == c.v_cache == "f32"
    assert c.lower_pressure().weight_only == "fused"
    assert "--no-repack" in c.command(Path("cancel")) and "--weight-only" in c.command(Path("cancel"))
    for bad in (
        {"v_cache": "q8_0"},
        {"k_cache": "f16"},
        {"repack": True},
        {"weight_only": "guess"},
        {"gpu_mib": 1024},
        {"cpu_stripes": "on"},
        {"float_only": True},
        {"verify_window": 4},
    ):
        with pytest.raises(ValueError):
            replace(c, **bad)


@pytest.fixture
def cfg():
    model, worker = os.getenv("NEXUS_Q5_GGUF"), os.getenv("NEXUS_ENGINE")
    if not model or not worker:
        pytest.skip("set NEXUS_Q5_GGUF and NEXUS_ENGINE")
    return NativeConfig.for_model(
        worker,
        model,
        weight_only="fused",
        threads=4,
        threads_batch=4,
        context=512,
        telemetry=False,
        answers_mib=0,
    )


def test_native_fail_closed(cfg):
    args = [str(cfg.executable), "--model", str(cfg.model), "--diagnose", "--keep-weights"]
    outcome = json.loads(subprocess.check_output(args))
    selected = outcome["selection"]
    assert not selected["repack"] and selected["k_cache"] == selected["v_cache"] == "f32"
    assert selected["weight_only"] in {"reference", "fused"}
    for bad in (
        ["--gpu-mib", "2048"],
        ["--cpu-stripes", "adaptive"],
        ["--v-cache", "q8_0"],
        ["--k-cache", "f16"],
        ["--verify-window", "4"],
        ["--float-only"],
    ):
        check = subprocess.run([*args, *bad], capture_output=True, check=False, text=True)
        assert check.returncode and "weight_only_requires" in (check.stdout + check.stderr)
    with pytest.raises(EngineError, match="requires_native_f16_or_f32_weights"):
        replace(cfg, weight_only="off", float_only=True).diagnose()


def test_original_weights_and_lossless_replay(cfg):
    old = sha256(Path(cfg.model))
    # Cross the 32-token ubatch so earlier chunks have empty output logits.
    p = "Write an original short story of 400 words about a lighthouse keeper who finds a glass compass. Start the story directly."
    outputs = []
    for mode in ("reference", "fused"):
        c = replace(
            cfg,
            weight_only=mode,
            snapshot_codec="delta",
            snapshots_mib=64,
            slots=6,
            stride=8,
            checkpoint_decode=True,
        )
        with NexusSession(c) as s:
            ready = s.start()
            assert ready["requested_k_cache"] == ready["requested_v_cache"] == "f32"
            assert not ready["repack"] and ready["backend"] == "CPU"
            row = s.generate(p, max_tokens=24, reuse=True, cache=False, reset=True, chat=True)
            out = row["token_ids"]
            assert row["generator_calls"] == 1 and not row["reused_tokens"] and not row["hits"]
            audit = s.audit_snapshots()
            assert audit["verified"] == row["snapshots"] >= 2
            assert audit["verified_bytes"] == row["snapshot_full_raw_bytes"]
            info = s.status()
            for cache in ("k", "v"):
                assert set(info["observed_cache"][cache]) == {"f32"}
                assert info["observed_cache"][cache]["f32"] > 0
            use = info["weight_usage"]
            assert not use["completed_graph_discrepancies"]
            for kind in ("dense", "routed"):
                assert use[kind]["scheduled"] == use[kind]["entered"]
            assert use["routed"]["entered"] == use["routed_products"]
            assert use["dense"]["entered"] + use["routed"]["entered"] == use["products"]
            assert use["products"] and use["graphs_checked"]
            assert bool(use["fused_rows"]) == (ready["weight_only"] == "fused")
            repeat = s.generate(p, max_tokens=24, reuse=False, cache=False, reset=True, chat=True)
            assert repeat["token_ids"] == out
            outputs.append(out)
    assert outputs[0] == outputs[1]
    assert old == sha256(Path(cfg.model))


def test_target_header():
    header, engine = os.getenv("NEXUS_QWEN4_HEADER"), os.getenv("NEXUS_ENGINE")
    if not header or not engine:
        pytest.skip("optional incomplete header probe")
    c = NativeConfig.for_model(engine, header, weight_only="fused", telemetry=False)
    metadata = c.diagnose()
    assert metadata["architecture"] == "qwen4exp"
    assert metadata["metadata"]["expert_count"] == 256
    assert metadata["metadata"]["expert_used"] == 8
    assert not metadata["metadata"]["payload_complete"]
    assert "no_legacy_quantized_activation_fallback" in metadata["reasons"]
    with NexusSession(c) as s, pytest.raises(EngineError, match="truncated_gguf_weights"):
        s.start()
