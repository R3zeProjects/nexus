"""Public and concurrency contracts for Nexus Flow v2."""
import io
import os
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest

from nexus_simple import EngineError, NativeConfig, NexusSession
from nexus_simple.native_mailbox import Mailbox


def test_limits_and_compatibility():
    c = NativeConfig.for_model("worker", "model", weight_only="fused", prefill_ring="auto")
    assert c.k_cache == c.v_cache == "f32" and not c.repack
    cmd = c.command(Path("cancel"))
    assert cmd[cmd.index("--prefill-ring") + 1] == "auto"
    assert replace(c, stream_queue=4096).stream_queue == 4096
    for bad in (0, -1, 4097, 1.5, True, "2", None):
        with pytest.raises(ValueError):
            replace(c, stream_queue=bad)
        with pytest.raises(ValueError):
            Mailbox(bad)
    with pytest.raises(ValueError):
        NativeConfig.for_model("x", "x", prefill_ring="auto")
    for bad in ("AUTO", -1, 5, 1 << 64, False, 2.0, {}, []):
        with pytest.raises(ValueError):
            replace(c, prefill_ring=bad)
        with NexusSession(c) as s, pytest.raises(ValueError):
            s.generate("x", prefill_ring=bad)
        assert s.pid is None


def filled_reader():
    data = [f"line{i}\n".encode() for i in range(1000)]
    m = Mailbox(1)
    t = threading.Thread(target=m.drain, args=(io.BytesIO(b"".join(data)),), daemon=True)
    t.start()
    deadline = time.monotonic() + 3
    while not m.snapshot()["full_encounters"] and time.monotonic() < deadline:
        time.sleep(0.001)
    assert t.is_alive() and m.queue.full() and m.snapshot()["full_encounters"]
    return data, m, t


def test_slow_consumer_gets_exactly_one_copy_in_order():
    data, m, t = filled_reader()
    assert [m.queue.get(timeout=3) for _ in data] == data
    assert m.queue.get(timeout=3) is None
    t.join(timeout=3)
    assert m.snapshot()["observed_peak"] == 1 and m.snapshot()["blocked_ns"] > 0
    assert not t.is_alive() and m.queue.empty()


def test_shutdown_while_reader_is_blocked():
    _, m, t = filled_reader()
    m.retire()
    t.join(timeout=3)
    assert not t.is_alive()
    current = Mailbox(2)
    current.drain(io.BytesIO(b"only_new\n"))
    assert current.queue.get_nowait() == b"only_new\n" and current.queue.get_nowait() is None


@pytest.fixture()
def cfg():
    worker, model = os.getenv("NEXUS_ENGINE"), os.getenv("NEXUS_Q5_GGUF")
    if not worker or not model:
        pytest.skip("set NEXUS_ENGINE and NEXUS_Q5_GGUF")
    return NativeConfig.for_model(worker, model, context=512, threads=4, threads_batch=4,
                                  batch=16, ubatch=16, telemetry=False, prefill_ring="auto",
                                  stream_queue=1, weight_only="fused", answers_mib=0)


def test_one_live_worker_all_depths_and_reset(cfg):
    prompt = "Свет 🔷 — café, naïve. " * 4 + "Describe this scene in English."
    with NexusSession(cfg) as s:
        s.start()
        pid, expected = s.pid, None
        assert s.ready["flow_protocol"] == 2
        for depth, created in ((0, 0), (1, 1), (2, 1), (2, 0), (3, 1), (4, 1), ("auto", 0)):
            parts = []
            row = s.generate(prompt, chat=True, max_tokens=5, cache=False, reset=True, reuse=False,
                             prefill_ring=depth, on_token=parts.append)
            ids = row["token_ids"], row["output"], row["input_tokens"]
            assert s.pid == pid and "".join(parts) == row["output"]
            assert expected is None or expected == ids
            expected = ids
            if depth:
                flow = row["input_flow"]
                assert flow["slots"] == (depth if depth != "auto" else 1)
                assert flow["batches"] >= 4 and flow["prepared_rows"] == row["input_tokens"]
                assert flow["reused_sequence_rows"] and flow["pack_ns"] <= flow["pipeline_ns"]
                assert flow["arena_slots_created"] == created
            else:
                assert "input_flow" not in row
        assert s.stream_stats["observed_peak"] <= 1
        s.reset()
        row = s.generate(prompt, chat=True, max_tokens=5, cache=False, reuse=False, prefill_ring="auto")
        assert s.pid == pid and row["input_flow"]["arena_slots_created"] == 1
        assert expected[0] == row["token_ids"]


def test_callback_failure_cannot_poison_next_request(cfg):
    def fail(_):
        time.sleep(0.075)
        raise EngineError("consumer stopped", stage="generation")

    with NexusSession(cfg) as s:
        with pytest.raises(EngineError, match="consumer stopped"):
            s.generate("List 20 cities", chat=True, max_tokens=48, cache=False, on_token=fail)
        assert s.pid is None
        chunks = []
        row = s.generate("Hello", max_tokens=3, chat=True, cache=False, on_token=chunks.append)
        assert s.pid and row["output"] == "".join(chunks)


def test_pre_v2_worker_rejects_override_without_losing_session(cfg):
    old = os.getenv("NEXUS_BASE")
    if not old:
        pytest.skip("set NEXUS_BASE to the original archive worker")
    with NexusSession(replace(cfg, executable=Path(old), prefill_ring=1)) as s:
        s.start()
        pid = s.pid
        with pytest.raises(EngineError, match="worker_has_no_flow_override"):
            s.generate("Hello", prefill_ring=2)
        assert s.generate("Hello", max_tokens=2)["token_ids"] and s.pid == pid
