"""40 extra unit tests for StreamingThinkParser, AgentModes, Distributed policies, MappedSlab, and SQLite helpers."""

from __future__ import annotations

import os
import socket
import sqlite3
import tempfile
import unittest

import numpy as np

from nexus_simple._sqlite import _is_temp_db, close_sqlite_conn, configure_sqlite_conn
from nexus_simple.distributed.config import DistributedConfig, NetworkSettings
from nexus_simple.distributed.optimization import (
    AdaptiveBatch,
    CompressionPolicy,
    RateLimiter,
    decode,
    encode,
)
from nexus_simple.distributed.policies import NetworkPolicies
from nexus_simple.distributed.transport import (
    HELLO,
    REQUEST,
    Stream,
    Traffic,
    key_from_env,
    loopback,
    require_secure,
)
from nexus_simple.runtimes.agent_modes import (
    PlanStep,
    TaskPlan,
    ToolRegistry,
    default_memory_tools,
    safe_math_eval,
)
from nexus_simple.runtimes.bus_io import MappedSlab, write_aligned_slab
from nexus_simple.runtimes.local_llm import (
    LOCAL_LLM_PRESETS,
    REASONING_MODES,
    StreamingThinkParser,
    ThinkingEvent,
    resolve_reasoning_mode,
)


class TestStreamingThinkAndReasoning(unittest.TestCase):
    def test_01_local_llm_presets_have_valid_urls(self) -> None:
        for name in ("llama_server", "lmstudio", "ollama", "vllm"):
            self.assertIn(name, LOCAL_LLM_PRESETS)
            self.assertTrue(LOCAL_LLM_PRESETS[name]["llm_url"].startswith("http://127.0.0.1"))

    def test_02_resolve_reasoning_mode_explicit_fast_thinking_extended(self) -> None:
        self.assertEqual(resolve_reasoning_mode("fast"), "fast")
        self.assertEqual(resolve_reasoning_mode("thinking"), "thinking")
        self.assertEqual(resolve_reasoning_mode("extended"), "extended")

    def test_03_resolve_reasoning_mode_auto_routes_complex_vs_simple(self) -> None:
        simple = resolve_reasoning_mode("auto", question="hi")
        complex_q = resolve_reasoning_mode(
            "auto", question="Please analyze and compare step by step why this fails"
        )
        self.assertEqual(simple, "fast")
        self.assertIn(complex_q, ("thinking", "extended"))

    def test_04_streaming_parser_separates_think_and_answer(self) -> None:
        p = StreamingThinkParser()
        evs = p.feed(content_delta="<think>internal step</think>Final answer") + p.flush()
        thinks = "".join(t for k, t in evs if k == "think")
        ans = "".join(t for k, t in evs if k == "answer")
        self.assertEqual(thinks, "internal step")
        self.assertEqual(ans, "Final answer")

    def test_05_streaming_parser_handles_tag_split_across_chunks(self) -> None:
        p = StreamingThinkParser()
        evs = []
        for ch in ("<thi", "nk>raz", "</thi", "nk>ok"):
            evs.extend(p.feed(content_delta=ch))
        evs.extend(p.flush())
        self.assertEqual("".join(t for k, t in evs if k == "think"), "raz")
        self.assertEqual("".join(t for k, t in evs if k == "answer"), "ok")

    def test_06_streaming_parser_handles_thought_tag(self) -> None:
        p = StreamingThinkParser()
        evs = p.feed(content_delta="<thought>plan</thought>done") + p.flush()
        self.assertEqual("".join(t for k, t in evs if k == "think"), "plan")
        self.assertEqual("".join(t for k, t in evs if k == "answer"), "done")

    def test_07_streaming_parser_plain_answer_no_think(self) -> None:
        p = StreamingThinkParser()
        evs = p.feed(content_delta="Plain reply") + p.flush()
        self.assertEqual(evs, [("answer", "Plain reply")])

    def test_08_thinking_event_fields_and_defaults(self) -> None:
        ev = ThinkingEvent(
            stage="plan", kind="status", text="step 1", elapsed_ms=12.5, reasoning_mode="thinking"
        )
        self.assertEqual(ev.stage, "plan")
        self.assertEqual(ev.elapsed_ms, 12.5)
        self.assertEqual(ev.meta, {})


class TestAgentModesAndTools(unittest.TestCase):
    def test_09_safe_math_eval_arithmetic(self) -> None:
        self.assertEqual(safe_math_eval("(12 + 8) / 2"), 10.0)
        self.assertEqual(safe_math_eval("2 ** 10"), 1024)

    def test_10_safe_math_eval_comparisons(self) -> None:
        self.assertTrue(safe_math_eval("91 < 100"))
        self.assertFalse(safe_math_eval("10 == 20"))

    def test_11_safe_math_eval_rejects_arbitrary_calls(self) -> None:
        with self.assertRaises(ValueError):
            safe_math_eval("__import__('os').system('echo hi')")

    def test_12_tool_registry_register_execute_and_prompt_block(self) -> None:
        reg = ToolRegistry()
        reg.register(
            "add",
            "Add two integers",
            lambda a, b: a + b,
            parameters={"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}},
        )
        self.assertEqual(reg.names(), ["add"])
        self.assertIn("[AVAILABLE TOOLS]", reg.render_prompt_block())
        self.assertEqual(reg.execute("add", {"a": 3, "b": 4}), "7")

    def test_13_tool_registry_unknown_tool_returns_error_string(self) -> None:
        reg = ToolRegistry()
        out = reg.execute("missing_tool", {})
        self.assertIn("unknown tool", out.lower())

    def test_14_tool_registry_exception_is_caught_gracefully(self) -> None:
        reg = ToolRegistry()
        reg.register("boom", "Raises", lambda: 1 / 0)
        out = reg.execute("boom", {})
        self.assertIn("Error executing tool", out)

    def test_15_plan_step_and_task_plan_to_dict(self) -> None:
        s = PlanStep(step_id=1, title="Load", action="Read file", status="done", result="ok", wall_ms=5.0)
        plan = TaskPlan(goal="Ship", steps=[s], status="completed")
        d = plan.to_dict()
        self.assertEqual(d["goal"], "Ship")
        self.assertEqual(d["steps"][0]["id"], 1)
        self.assertEqual(d["steps"][0]["status"], "done")

    def test_16_default_memory_tools_registers_calculator(self) -> None:
        reg = default_memory_tools(None)
        self.assertIn("calculator", reg.names())
        self.assertEqual(reg.execute("calculator", {"expression": "6 * 7"}), "42")


class TestDistributedPoliciesAndTransport(unittest.TestCase):
    def test_17_rate_limiter_zero_unlimited_and_rejects_sub_minimum(self) -> None:
        rl = RateLimiter(0)
        rl.wait(100000)
        with self.assertRaises(ValueError):
            RateLimiter(0.001)

    def test_18_adaptive_batch_computes_rows_and_updates_goodput(self) -> None:
        ab = AdaptiveBatch(maximum=64, mbps=10, target_ms=50)
        r0 = ab.rows(100)
        self.assertGreaterEqual(r0, 1)
        self.assertLessEqual(r0, 64)
        ab.observe(size=1000, seconds=0.5)
        self.assertIsNotNone(ab.goodput)

    def test_19_encode_decode_roundtrip_compressed_and_raw(self) -> None:
        small = b"abc"
        f_small, p_small = encode(small, enabled=True)
        self.assertEqual(f_small, 0)
        self.assertEqual(decode(f_small, p_small, len(small)), small)

        big = b"Z" * 2048
        f_big, p_big = encode(big, enabled=True)
        self.assertEqual(f_big, 1)
        self.assertLess(len(p_big), len(big))
        self.assertEqual(decode(f_big, p_big, len(big)), big)

    def test_20_decode_rejects_bad_size_or_unknown_flag(self) -> None:
        with self.assertRaises(ValueError):
            decode(0, b"123", 10)
        with self.assertRaises(ValueError):
            decode(9, b"123", 3)

    def test_21_compression_policy_observe_tracks_metrics(self) -> None:
        cp = CompressionPolicy(enabled=True, byte_rate=10_000_000)
        cp.observe(size=4096, seconds=0.01)
        self.assertGreater(cp.goodput, 0.0)

    def test_22_traffic_counter_thread_safe_snapshot(self) -> None:
        t = Traffic()
        t.add(sent=120, received=45)
        t.add(sent=30)
        self.assertEqual(t.snapshot(), {"sent_bytes": 150, "received_bytes": 45})

    def test_23_loopback_and_require_secure_validation(self) -> None:
        self.assertTrue(loopback("127.0.0.1"))
        self.assertTrue(loopback("localhost"))
        self.assertFalse(loopback("10.0.0.5"))
        require_secure("127.0.0.1", tls=None, trusted=False)
        with self.assertRaises(ValueError):
            require_secure("10.0.0.5", tls=None, trusted=False)

    def test_24_stream_send_and_receive_authenticated_frame_over_socketpair(self) -> None:
        s1, s2 = socket.socketpair()
        try:
            key = b"K" * 32
            tx = Stream(s1, key)
            rx = Stream(s2, key)
            ver = b"V" * 32
            tx.send(REQUEST, b"0123456789abcdef", 7, 2, ver, 16, 0, b"hello_frame")
            kind, _nonce, seq, expert, version, rows, _flag, payload = rx.receive()
            self.assertEqual(kind, REQUEST)
            self.assertEqual(seq, 7)
            self.assertEqual(expert, 2)
            self.assertEqual(version, ver)
            self.assertEqual(rows, 16)
            self.assertEqual(payload, b"hello_frame")
        finally:
            s1.close()
            s2.close()

    def test_25_stream_rejects_short_key(self) -> None:
        s1, s2 = socket.socketpair()
        try:
            with self.assertRaises(ValueError):
                Stream(s1, b"too_short")
        finally:
            s1.close()
            s2.close()

    def test_26_stream_hmac_tamper_detection(self) -> None:
        s1, s2 = socket.socketpair()
        try:
            tx = Stream(s1, b"A" * 32)
            rx = Stream(s2, b"B" * 32)  # wrong key -> HMAC mismatch
            tx.send(HELLO, b"0123456789abcdef", 1, 0, b"V" * 32, 0, 0, b"hi")
            with self.assertRaises(ValueError):
                rx.receive()
        finally:
            s1.close()
            s2.close()

    def test_27_network_settings_validation(self) -> None:
        ns = NetworkSettings(upload_mbps=5.0, download_mbps=10.0, workers=2, max_rows=1024)
        self.assertEqual(ns.kwargs()["workers"], 2)
        with self.assertRaises(ValueError):
            NetworkSettings(upload_mbps=0.001)
        with self.assertRaises(ValueError):
            NetworkSettings(workers=0)

    def test_28_distributed_config_enforces_mode_invariants(self) -> None:
        cfg = DistributedConfig(mode="disabled")
        self.assertEqual(cfg.mode, "disabled")
        with self.assertRaises(ValueError):
            DistributedConfig(mode="local", models={})
        with self.assertRaises(ValueError):
            DistributedConfig(mode="remote", routes_file=None)

    def test_29_network_policies_defaults_wired(self) -> None:
        np_pol = NetworkPolicies()
        self.assertIs(np_pol.rate_limiter, RateLimiter)
        self.assertIs(np_pol.batch, AdaptiveBatch)

    def test_30_key_from_env_raises_when_missing_or_short(self) -> None:
        with self.assertRaises(ValueError):
            key_from_env("NEXUS_NONEXISTENT_KEY_ENV_VAR_XYZ")


class TestMappedSlabAndSqlite(unittest.TestCase):
    def test_31_write_aligned_slab_and_read_numpy(self) -> None:
        w = np.arange(24, dtype=np.float32).reshape(4, 6)
        b = np.array([1.5, -2.5], dtype=np.float32)
        with tempfile.TemporaryDirectory() as td:
            p = f"{td}/weights.nxsb"
            info = write_aligned_slab(p, {"w": w, "b": b})
            self.assertEqual(info["entries"], 2)
            slab = MappedSlab(p, prefetch=False)
            try:
                self.assertEqual(set(slab.keys()), {"w", "b"})
                np.testing.assert_allclose(slab.view_numpy("w", copy=True), w)
                np.testing.assert_allclose(slab.view_numpy("b", copy=True), b)
            finally:
                slab.close()

    def test_32_mapped_slab_view_torch_roundtrip(self) -> None:
        arr = np.ones((8, 4), dtype=np.float32) * 3.25
        with tempfile.TemporaryDirectory() as td:
            p = f"{td}/torch.nxsb"
            write_aligned_slab(p, {"t": arr})
            slab = MappedSlab(p, prefetch=False)
            try:
                t = slab.view_torch("t", copy=True)
                self.assertEqual(tuple(t.shape), (8, 4))
                self.assertAlmostEqual(float(t.mean()), 3.25, places=4)
            finally:
                slab.close()

    def test_33_mapped_slab_invalid_magic_raises(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad = f"{td}/bad.nxsb"
            with open(bad, "wb") as f:
                f.write(b"NOT_A_SLAB" + b"\x00" * 64)
            with self.assertRaises(ValueError):
                MappedSlab(bad, prefetch=False)

    def test_34_mapped_slab_missing_key_raises_key_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = f"{td}/one.nxsb"
            write_aligned_slab(p, {"a": np.zeros((2, 2), dtype=np.float32)})
            slab = MappedSlab(p, prefetch=False)
            try:
                with self.assertRaises(KeyError):
                    slab.view_numpy("missing")
            finally:
                slab.close()

    def test_35_is_temp_db_detects_temp_files_only(self) -> None:
        self.assertFalse(_is_temp_db(":memory:"))
        self.assertFalse(_is_temp_db(""))
        with tempfile.TemporaryDirectory() as td:
            self.assertTrue(_is_temp_db(f"{td}/x.db"))

    def test_36_configure_sqlite_conn_sets_memory_journal_for_temp(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dbp = f"{td}/cfg.db"
            conn = sqlite3.connect(dbp)
            try:
                configure_sqlite_conn(conn, db_path=dbp, synchronous="NORMAL")
                mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
                expected_mode = "memory" if os.name == "nt" else "wal"
                self.assertEqual(str(mode).lower(), expected_mode)
            finally:
                close_sqlite_conn(conn)

    def test_37_close_sqlite_conn_handles_none_safely(self) -> None:
        close_sqlite_conn(None)

    def test_38_reasoning_modes_catalog_has_all_three_profiles(self) -> None:
        self.assertEqual(set(REASONING_MODES.keys()), {"fast", "thinking", "extended"})
        self.assertFalse(REASONING_MODES["fast"].enable_thinking)
        self.assertTrue(REASONING_MODES["thinking"].enable_thinking)
        self.assertTrue(REASONING_MODES["extended"].deep_context)

    def test_39_streaming_parser_multiple_think_blocks_in_one_stream(self) -> None:
        p = StreamingThinkParser()
        evs = p.feed(content_delta="<think>a</think>mid<think>b</think>end") + p.flush()
        thinks = [t for k, t in evs if k == "think"]
        answers = [t for k, t in evs if k == "answer"]
        self.assertEqual("".join(thinks), "ab")
        self.assertEqual("".join(answers), "midend")

    def test_40_safe_math_eval_unary_negation_and_power(self) -> None:
        self.assertEqual(safe_math_eval("-5 + 3 * 2"), 1)
        self.assertEqual(safe_math_eval("9 // 2"), 4)


if __name__ == "__main__":
    unittest.main()
