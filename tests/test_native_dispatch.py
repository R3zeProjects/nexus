"""Registry, flat compatibility and real cross-family native calls."""

import json
import os
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from nexus_simple import EngineError, NativeConfig, NexusMemory, NexusSession


@pytest.fixture
def cpu_config():
    if not os.getenv("NEXUS_ENGINE") or not os.getenv("NEXUS_GGUF"):
        pytest.skip("set NEXUS_ENGINE and NEXUS_GGUF for the Qwen2.5 0.5B fixture")
    return NativeConfig.for_model(
        os.environ["NEXUS_ENGINE"],
        os.environ["NEXUS_GGUF"],
        threads=3,
        threads_batch=3,
        telemetry=False,
        context=512,
    )


def test_autoselect_memory_before_native_io():
    with (
        NexusMemory(embed_provider="hash_offline", use_bpcn=False, vector_backend="memory") as mem,
        NexusSession.auto("not-present", "does-not-exist.gguf", telemetry=False) as session,
    ):
        mem.ingest("The frequency of Sensor Zorb is 91 MHz.")
        row = session.ask(mem, "What is the frequency of Sensor Zorb?", allow_exact=True)
        assert row["output"] == "91 MHz" and row["generator_calls"] == 0 and session.pid is None


def test_with_and_without_dispatch():
    c = NativeConfig(Path("engine"), Path("m"))
    assert "--variant" not in c.command(Path("cancel"))
    assert replace(c, variant="auto").lower_pressure().variant == "auto"
    with pytest.raises(ValueError):
        replace(c, variant="../bad")
    with pytest.raises(ValueError):
        replace(c, cpu_stripes="unsafe")
    assert "--threads" not in NativeConfig.for_model("a", "b").command(Path("cancel"))
    assert "--threads" in NativeConfig.for_model("a", "b", threads=4).command(Path("cancel"))


def test_diagnose_and_mismatch(cpu_config, tmp_path):
    inventory = json.loads(subprocess.check_output([cpu_config.executable, "--list-variants"]))
    assert "gpt2" in inventory["families"]["gpt"] and "qwen4exp" in inventory["families"]["qwen4"]
    value = cpu_config.diagnose()
    import shutil

    renamed = tmp_path / "gpt2-guessed-by-name.bin"
    try:
        renamed.hardlink_to(cpu_config.model)
    except OSError:
        shutil.copyfile(cpu_config.model, renamed)
    assert replace(cpu_config, model=renamed).diagnose() == value
    assert value["eligible_matvec_tensors"] > 0
    assert value["cpu_kernel_build"] in {"x86-avx2", "x86-avx512-vnni", "portable-backend"}
    assert value["metadata"]["matvec_candidates"]
    assert (
        value["architecture"] == "qwen2"
        and value["variant"] == "qwen"
        and value["metadata"]["payload_complete"]
    )
    assert replace(cpu_config, variant="generic").diagnose()["graph_top1"] is False
    with pytest.raises(EngineError, match="variant_mismatch"):
        replace(cpu_config, variant="gpt").diagnose()
    with pytest.raises(EngineError, match="requested_gpu_unavailable"):
        replace(cpu_config, gpu_mib=512, device="absent-device").diagnose()
    bad = tmp_path / "qwen4-uncertain.gguf"
    bad.write_bytes(b"not a GGUF")
    with pytest.raises(EngineError):
        replace(cpu_config, model=bad).diagnose()
    with cpu_config.model.open("rb") as f:
        bad.write_bytes(f.read(32 * 1024**2))
    broken = replace(cpu_config, model=bad)
    assert not broken.diagnose()["metadata"]["payload_complete"]
    with NexusSession(broken) as session, pytest.raises(EngineError, match="truncated_gguf_weights"):
        session.start()


def test_auto_top1_lossless_and_repeat(cpu_config):
    prompt = "Write a short story about a blue lighthouse in the mountains."
    with NexusSession(replace(cpu_config, variant="manual")) as s:
        manual = s.generate(prompt, max_tokens=32, reset=True, reuse=False, cache=False)
    c = replace(
        cpu_config, snapshot_codec="delta", snapshots_mib=64, slots=6, stride=8, checkpoint_decode=True
    )
    with NexusSession(c) as s:
        i = s.start()
        assert i["prefill_policy"] == "native"
        assert i["selection"]["variant"] == "qwen" and i["greedy"] == "graph_top1"
        a = s.generate(prompt, max_tokens=32, reset=True, cache=False)
        audit = s.audit_snapshots()
        assert a["snapshots"] >= 2 and audit["verified"] == a["snapshots"]
        assert audit["verified_bytes"] == a["snapshot_full_raw_bytes"]
        if i["cpu_stripes"] and os.environ.get("NEXUS_REQUIRE_STRIPES"):
            assert s.status()["cpu_stripe_calls"] > 0
        again = s.generate(prompt, max_tokens=32, reset=True, cache=False)
        assert manual["token_ids"] == a["token_ids"] == again["token_ids"]


@pytest.mark.parametrize(
    ("file", "arch", "branch"),
    [("smollm", "llama", "llama"), ("stories", "llama", "llama"), ("gpt2", "gpt2", "gpt")],
)
def test_real_family(cpu_config, file, arch, branch):
    if not os.getenv("NEXUS_FIXTURES"):
        pytest.skip("set NEXUS_FIXTURES for the documented cross-family GGUF files")
    model = Path(os.environ["NEXUS_FIXTURES"]) / (file + ".gguf")
    with NexusSession.auto(
        cpu_config.executable, model, threads=3, threads_batch=3, telemetry=False
    ) as session:
        sel = session.start()["selection"]
        assert sel["architecture"] == arch and sel["variant"] == branch
        assert sel["context"] <= sel["metadata"]["context_length"]
        row = session.generate(
            "The bright sun shone over the valley,", max_tokens=12, cache=False, reuse=False
        )
        assert row["generated_tokens"] > 0 and row["path"] == "cold"


def test_feedback_transport(cpu_config):
    with pytest.raises(ValueError):
        replace(cpu_config, cpu_stripes="adaptive", gpu_mib=256)
    with pytest.raises(ValueError):
        replace(cpu_config, cpu_stripes="adaptive", verify_window=4)
    q = "Write a short story about a blue lighthouse in the mountains."
    cfg = replace(cpu_config, answers_mib=0, reuse=False)
    with NexusSession(replace(cfg, cpu_stripes="off")) as s:
        plain = s.generate(q, max_tokens=36, reuse=False, cache=False, reset=True)
    with NexusSession(replace(cfg, cpu_stripes="adaptive")) as s:
        assert s.start()["cpu_transport"] == "adaptive"
        for _ in range(2):
            row = s.generate(q, max_tokens=36, reuse=False, cache=False, reset=True)
            t = row["transport"]
            assert row["token_ids"] == plain["token_ids"]
            assert t["steps"] == len(row["token_ids"]) - 1 == t["bands_steps"] + t["dynamic_steps"]
            assert t["probes"] == 8 and t["rounds"] == 1 and t["lane_switches"] >= 4
            assert row["generator_calls"] == 1 and row["reused_tokens"] == 0
