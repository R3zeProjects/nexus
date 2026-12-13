"""Opt-in approximation is disjoint from demand-mapped dense weights."""

import os
from dataclasses import replace
from pathlib import Path

import pytest

from nexus_simple import EngineError, NativeConfig, NexusSession


def test_recovery_api_defaults_and_guards():
    plain = NativeConfig.for_model("worker", "original.gguf", weight_only="fused")
    assert plain.residual == "baseline" and not plain.dense_window_mib
    original = plain.command(Path("cancel"))
    assert "--dense-window-mib" not in original and "--residual" not in original
    test = replace(plain, residual="repair", dense_window_mib=144, map_policy="demand")
    args = test.command(Path("cancel"))
    assert args[args.index("--dense-window-mib") + 1] == "144"
    assert args[args.index("--residual") + 1] == "repair"
    assert test.lower_pressure().dense_window_mib == 144
    assert test.lower_pressure().residual == "repair"
    for overrides in (
        {"residual": "auto"},
        {"residual": 2},
        {"weight_only": "reference"},
        {"weight_only": "off"},
        {"dense_window_mib": -1},
        {"dense_window_mib": True},
        {"dense_window_mib": 144.0},
        {"dense_window_mib": 1048577},
        {"map_policy": "legacy"},
        {"working_mib": 144},
        {"working_mib": 160, "expert_window_mib": 16},
        {"gpu_mib": 1024},
        {"k_cache": "f16", "v_cache": "f16"},
    ):
        with pytest.raises(ValueError):
            replace(test, **overrides)


@pytest.fixture
def qwen():
    worker, model = os.getenv("NEXUS_ENGINE"), os.getenv("NEXUS_Q5_GGUF")
    if not worker or not model:
        pytest.skip("set NEXUS_ENGINE and NEXUS_Q5_GGUF to Qwen2.5 0.5B Q5_K_M")
    return NativeConfig.for_model(
        worker, model, weight_only="fused", context=512, threads=4, threads_batch=4,
        batch=64, ubatch=32, prefill_ring="auto", map_policy="demand", kv_pages="demand",
        answers_mib=0, reuse=False, telemetry=False,
    )


@pytest.mark.parametrize("mode", ["baseline", "lean", "repair"])
def test_qwen_dense_equal_ids_and_effective_gates(qwen, mode):
    results = []
    for cap in (0, 144):
        cfg = replace(qwen, residual=mode, dense_window_mib=cap)
        plan = cfg.diagnose()
        assert plan["residual_mode"] == mode and plan["dense_window_mib"] == cap
        with NexusSession(cfg) as session:
            hello = session.start()
            assert hello["residual_mode"] == mode and hello["dense_window_mib"] == cap
            r = session.generate("At the end of the road", chat=False, max_tokens=8, cache=False, reset=True, reuse=False)
            status = session.status()
            assert not r["reused_tokens"] and not r["hits"] and r["generator_calls"] == 1
            assert not status["weight_usage"]["completed_graph_discrepancies"]
            assert set(status["observed_cache"]["k"]) == set(status["observed_cache"]["v"]) == {"f32"}
            assert ("dense_views" in status) == bool(cap)
            if cap:
                view = status["dense_views"]
                assert 0 < view["peak_bytes"] <= view["limit_bytes"] == cap * 2**20
                assert not view["failures"] and view["evicted"] and view["opened"]
            cost = status["residual"]
            if mode != "baseline":
                assert 0 < cost["skipped"] < cost["eligible"]
                assert bool(cost["restored"]) == (mode == "repair")
                assert cost["restored"] + cost["skipped"] < cost["eligible"]
                assert cost["logical_unread_bytes"] and cost["unread_rows"]
            else:
                assert cost is None
            results.append((r["token_ids"], cost))
    assert results[0][0] and results[0] == results[1]


def test_dense_rejection_does_not_read_original_unbounded(qwen):
    with NexusSession(replace(qwen, dense_window_mib=1)) as session:
        with pytest.raises(EngineError, match="dense_window_too_small:min_bytes="):
            session.generate("A river runs", max_tokens=1, chat=False, cache=False, reset=True, reuse=False)
        status = session.status()
        assert status["dense_views"]["admission_rejections"] == 1
        assert status["dense_views"]["peak_bytes"] <= 2**20


def test_anchor_api_rejects_bad_settings():
    cfg = NativeConfig.for_model("worker", "original.gguf", weight_only="fused")
    assert cfg.dense_policy == "legacy"
    assert "--dense-policy" not in cfg.command(Path("cancel"))
    with pytest.raises(ValueError):
        replace(cfg, dense_policy="anchor")
    good = replace(cfg, dense_policy="anchor", dense_window_mib=144)
    cmd = good.command(Path("cancel"))
    assert cmd[cmd.index("--dense-policy") + 1] == "anchor"
    assert good.lower_pressure().dense_policy == "anchor"
    for overrides in ({"dense_policy": "guess"}, {"dense_policy": None},
                      {"map_policy": "legacy"}, {"gpu_mib": 512}, {"weight_only": "off"},
                      {"working_mib": 144}, {"working_mib": 160, "expert_window_mib": 16}):
        with pytest.raises(ValueError):
            replace(good, **overrides)


@pytest.mark.parametrize("mode", ["baseline", "repair"])
def test_anchor_golden_and_hits(qwen, mode):
    runs = []
    for policy in ("legacy", "anchor"):
        cfg = replace(qwen, dense_window_mib=144, dense_policy=policy, residual=mode)
        assert cfg.diagnose()["dense_policy"] == policy
        with NexusSession(cfg) as session:
            assert session.start()["dense_policy"] == policy
            r = session.generate("At the end of the road", chat=False, max_tokens=8, cache=False, reset=True, reuse=False)
            status = session.status()
            runs.append((r["token_ids"], status["residual"]))
            v = status["dense_views"]
            assert v["policy"] == policy and not v["failures"]
            assert 0 < v["peak_bytes"] <= v["limit_bytes"] == 144 * 2**20
            assert v["selected"] == v["hits"] + v["opened"]
            assert v["opened_charged_bytes"] - v["evicted_charged_bytes"] == v["live_bytes"]
            assert v["requested_bytes"] == v["hit_bytes"] + v["opened_bytes"]
            assert v["anchor_hits"] == (len(r["token_ids"]) - 1 if policy == "anchor" else 0)
            if policy == "anchor":
                assert v["anchor_bytes"] == 144643072 and v["hit_bytes"] >= v["anchor_hits"] * v["anchor_bytes"]
            assert set(status["observed_cache"]["k"]) == set(status["observed_cache"]["v"]) == {"f32"}
    assert runs[0] == runs[1]


def test_bands_config_guard():
    src = NativeConfig.for_model("worker", "original.gguf")
    assert src.decode_policy == "legacy" and "--decode-policy" not in src.command(Path("cancel"))
    with pytest.raises(ValueError):
        replace(src, decode_policy="bands")
    for value in (None, "fastest", True):
        with pytest.raises(ValueError):
            NativeConfig.for_model("worker", "model", weight_only="fused", decode_policy=value)
    with pytest.raises(ValueError):
        NativeConfig.for_model("worker", "model", weight_only="reference", decode_policy="bands")


@pytest.mark.parametrize("residual", ["baseline", "repair"])
def test_combo_preserves_exact_sequence_and_work(qwen, residual):
    outputs = []
    for mode in ("legacy", "bands"):
        cfg = replace(qwen, residual=residual, dense_window_mib=144, dense_policy="anchor", decode_policy=mode)
        assert cfg.diagnose()["decode_policy"] == mode
        with NexusSession(cfg) as session:
            assert session.start()["decode_policy"] == mode
            r = session.generate("At the end of the road", chat=False, max_tokens=8, cache=False, reset=True, reuse=False)
            status = session.status()
            outputs.append((r["token_ids"], status["residual"]))
            assert status["dense_views"]["anchor_hits"] == len(r["token_ids"]) - 1
            if mode == "bands":
                s = status["bands"]
                assert s["products"] > 0 and 0 < s["jobs"] < s["legacy_jobs"]
            else:
                assert status["bands"] is None
            assert not status["weight_usage"]["completed_graph_discrepancies"]
    assert outputs[0] == outputs[1]
