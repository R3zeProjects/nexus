"""Public API coverage. Use the small Qwen2.5 0.5B Q5_K_M fixture, not a 40 GB model."""
import os
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest

from nexus_simple import EngineError, NativeConfig, NexusSession


def test_ring_configuration():
    c = NativeConfig.for_model("worker", "model", weight_only="fused", prefill_ring=2)
    assert c.lower_pressure().prefill_ring == 0
    assert "--prefill-ring" in c.command(Path("cancel"))
    assert "--prefill-ring" not in replace(c, prefill_ring=0).command(Path("cancel"))
    for bad in (-1, 5, True, 2.5, "2"):
        with pytest.raises(ValueError):
            replace(c, prefill_ring=bad)
    with pytest.raises(ValueError):
        replace(c, weight_only="off")
    with pytest.raises(ValueError):
        replace(c, gpu_mib=512)


@pytest.fixture()
def cfg():
    worker, model = os.getenv("NEXUS_ENGINE"), os.getenv("NEXUS_Q5_GGUF")
    if not worker or not model:
        pytest.skip("set NEXUS_ENGINE and NEXUS_Q5_GGUF")
    return NativeConfig.for_model(worker, model, context=512, threads=4, threads_batch=4,
                                  batch=16, ubatch=16, telemetry=False, prefill_ring=2,
                                  weight_only="fused", answers_mib=0)


def test_paired_ids_and_deltas(cfg):
    previous = None
    for slots in (0, 1, 2, 4):
        with NexusSession(replace(cfg, prefill_ring=slots)) as session:
            chunks = []
            row = session.generate("Свет 🔷 — café, naïve. " * 7 + "Describe the scene in English.",
                                   system="Be precise.", max_tokens=6, chat=True, cache=False,
                                   reuse=False, reset=True, on_token=chunks.append)
            current = row["token_ids"], row["output"], row["input_tokens"]
            assert previous is None or current == previous
            previous = current
            assert "".join(chunks) == row["output"]
            assert row["input_tokens"] > cfg.batch * 4
            if slots:
                flow = row["input_flow"]
                assert flow["slots"] == slots
                assert flow["output_rows_not_requested"] == flow["batches"] - 1
                assert flow["peak_published_id_bytes"] <= cfg.batch * slots * 4
            else:
                assert "input_flow" not in row


def test_serial_guard_cache_and_checkpoint(cfg):
    c = replace(cfg, snapshots_mib=48, slots=3, stride=11, prefill_policy="stride", answers_mib=1)
    with NexusSession(c) as session:
        single = session.generate("Hello", max_tokens=2, cache=False, reset=True)
        assert single["input_flow"]["serial_reason"] == "single_batch"
        prompt = "The red fox crossed a river. " * 8 + "Which animal?"
        first = session.generate(prompt, chat=True, max_tokens=4, cache=False, reset=True)
        restored = session.generate(prompt, chat=True, max_tokens=4, restore_only=True)
        assert restored["path"] == "checkpoint" and restored["reused_tokens"] > 0
        assert first["token_ids"] == restored["token_ids"]
        hit = session.generate(prompt, chat=True, max_tokens=4)
        assert hit["path"] == "answer_cache" and "input_flow" not in hit
        assert hit["token_ids"] == first["token_ids"]


def test_cancel_deadline_and_recovery(cfg):
    with NexusSession(cfg) as session:
        session.start()
        prompt = "river " * 320
        with pytest.raises(EngineError, match="deadline"):
            session.generate(prompt, timeout=0.001, cache=False)
        stopped = threading.Event()

        def cancel():
            for _ in range(100):
                if stopped.wait(0.06) or session.cancel():
                    return

        thread = threading.Thread(target=cancel)
        thread.start()
        try:
            with pytest.raises(EngineError, match="cancelled"):
                session.generate(prompt, max_tokens=4, cache=False)
        finally:
            stopped.set()
            thread.join(2)
        assert not thread.is_alive()
        assert session.generate("Write a story.", chat=True, max_tokens=3, cache=False)["token_ids"]
        assert session.restarts == 0
