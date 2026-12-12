"""The public native path must not pull in the optional ML stack."""

import os
import pickle
from pathlib import Path
import subprocess
import sys
import pytest
from nexus_simple import NativeConfig, NexusSession


def test_native_imports_and_lazy_memory():
    script = """
import sys
sys.path.insert(0,sys.argv[1])
import nexus_simple as n
assert set(n.__all__) <= set(dir(n))
from nexus_simple import NativeConfig,NexusSession
from nexus_simple.native_engine import NativeConfig as Real
assert n.NativeConfig is NativeConfig is Real
assert not {'torch','numpy','PIL'} & sys.modules.keys()
from nexus_simple import NexusMemory
with NexusMemory(embed_provider='hash_offline',use_bpcn=False,vector_backend='memory') as mem:
    mem.ingest("The frequency of Sensor Zorb is 91 MHz.")
    result=mem.ask_context("What is the frequency of Sensor Zorb?",check_cold=False,promote_cold=False)
    assert result.retrieved_value=='91 MHz'
assert 'torch' not in sys.modules
from nexus_simple.memory_core.session import NeuralRouter,DEFAULT
from nexus_simple.memory_core.neural import NeuralRouter as actual,DEFAULT as anchor
assert NeuralRouter is actual and DEFAULT==anchor
"""
    subprocess.run([sys.executable, "-B", "-c", script, str(Path(__file__).resolve().parents[1])], check=True)


def test_kv_pages_profile():
    for value in ("demand", "unknown"):
        with pytest.raises(ValueError):
            NativeConfig(Path("worker"), Path("file"), kv_pages=value)
    for value in ("eager", "auto", "demand"):
        cfg = NativeConfig.for_model("worker", "file", kv_pages=value, weight_only="fused")
        assert pickle.loads(pickle.dumps(cfg)) == cfg
        assert ("--kv-pages" in cfg.command(Path("cancel"))) == (value != "auto")
        assert cfg.lower_pressure().kv_pages == value


@pytest.mark.skipif(
    not os.getenv("NEXUS_Q5_GGUF") or not os.getenv("NEXUS_ENGINE"),
    reason="requires actual fixture and CPU worker",
)
def test_eager_demand_real_worker():
    ids = []
    for policy in ("eager", "demand", "auto"):
        cfg = NativeConfig.for_model(
            os.environ["NEXUS_ENGINE"],
            os.environ["NEXUS_Q5_GGUF"],
            weight_only="fused",
            kv_pages=policy,
            context=2048,
            threads=4,
            threads_batch=4,
            answers_mib=0,
            reuse=False,
        )
        with NexusSession(cfg) as worker:
            h = worker.start()
            assert h["n_ctx"] == 2048 and h["weight_only"] == "fused"
            assert h["kv_pages"]["requested"] == policy
            assert bool(h["kv_pages"]["mapped_bytes"]) == (policy != "eager")
            for _ in range(2):
                v = worker.generate(
                    "The young musician put the old violin down on the table and",
                    max_tokens=12,
                    reset=True,
                    reuse=False,
                    cache=False,
                )
                assert v["generator_calls"] == 1 and not v["reused_tokens"] and not v["hits"]
                ids.append(v["token_ids"])
            status = worker.status()
            assert set(status["observed_cache"]["k"]) == set(status["observed_cache"]["v"]) == {"f32"}
            assert not status["weight_usage"]["completed_graph_discrepancies"]
    assert len(ids[0]) == 12 and all(item == ids[0] for item in ids)
