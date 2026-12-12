"""Opt-in CPU MoE views, no new quantization or unchecked cache reads."""

import os
from dataclasses import replace
from pathlib import Path

import pytest

from nexus_simple import EngineError, NativeConfig, NexusSession


def test_native_expert_window_contract():
    c = NativeConfig.for_model("worker", "original.gguf", weight_only="fused")
    assert "--map-policy" not in c.command(Path("cancel"))
    assert "--expert-window-mib" not in c.command(Path("cancel"))
    v = replace(c, map_policy="demand", expert_window_mib=256)
    args = v.command(Path("cancel"))
    assert args[args.index("--map-policy") + 1] == "demand"
    assert args[args.index("--expert-window-mib") + 1] == "256"
    assert v.lower_pressure().expert_window_mib == 256
    for bad in (
        {"map_policy": "other"},
        {"map_policy": "legacy"},
        {"weight_only": "off"},
        {"working_mib": 256},
        {"expert_window_mib": -1},
        {"expert_window_mib": True},
        {"expert_window_mib": 0.1},
    ):
        with pytest.raises(ValueError):
            replace(v, **bad)


def test_native_expert_window_real_moe():
    model, worker = os.getenv("NEXUS_HUIHUI_Q5"), os.getenv("NEXUS_ENGINE")
    if not worker or not model:
        pytest.skip("set NEXUS_HUIHUI_Q5 and NEXUS_ENGINE")
    c = NativeConfig.for_model(
        worker,
        model,
        weight_only="fused",
        context=128,
        threads=4,
        threads_batch=4,
        telemetry=False,
        reuse=False,
        answers_mib=0,
    )
    prompt = "Once upon a time, in a small village in the mountains, a girl named"
    assert c.diagnose()["metadata"]["expert_count"] == 3
    outputs = []
    for mode, window in (("legacy", 0), ("demand", 0), ("auto", 64), ("auto", 640)):
        with NexusSession(replace(c, map_policy=mode, expert_window_mib=window)) as s:
            ready = s.start()
            assert ready["map_policy"] == ("demand" if window else mode)
            for _ in range(2):
                reply = s.generate(prompt, max_tokens=6, chat=False, cache=False, reset=True, reuse=False)
                assert not reply["reused_tokens"] and not reply["hits"] and reply["generator_calls"] == 1
                outputs.append(reply["token_ids"])
            status = s.status()
            use = status["weight_usage"]
            assert use["routed"]["entered"] == use["routed"]["scheduled"] > 0
            assert not use["completed_graph_discrepancies"]
            assert set(status["observed_cache"]["k"]) == set(status["observed_cache"]["v"]) == {"f32"}
            assert ("expert_views" in status) == bool(window)
            if window:
                v = status["expert_views"]
                assert v["calls"] == use["routed_products"]
                assert v["selected"] == v["opened"] + v["hits"]
                assert v["peak_bytes"] <= v["limit_bytes"] == window * 2**20
                assert not v["failures"]
                assert v["evicted"] > 0 if window == 64 else v["hits"] > 0
    assert outputs[0] and all(x == outputs[0] for x in outputs)
    with (
        NexusSession(replace(c, expert_window_mib=1)) as s,
        pytest.raises(EngineError, match="expert_window_too_small"),
    ):
        s.generate(prompt, max_tokens=6, chat=False, cache=False, reset=True, reuse=False)
