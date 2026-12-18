"""Tests for multi-instance Department Mode DAG orchestrator, shared memory & resource pool."""
from __future__ import annotations

import tempfile
import threading
import time
import unittest

from nexus_simple.runtimes import (
    CLOUD_PROVIDER_PRESETS,
    MIN_SAFE_RAM_RESERVE_MIB,
    MIN_SAFE_VRAM_RESERVE_MIB,
    DepartmentEdge,
    DepartmentGraph,
    DepartmentNode,
    DepartmentRunner,
    ModelInstancePool,
    SharedDepartmentMemory,
    builtin_department_templates,
    check_runtime_headroom,
    compute_slot_ram_cap_mib,
    estimate_safe_instances,
    extract_artifact_contract,
    format_artifact_contract,
    generate_with_auto_continue,
    recommended_department_timeout,
)


class DepartmentGraphTests(unittest.TestCase):
    def test_waves_and_validation(self) -> None:
        g = DepartmentGraph(
            id="g1",
            name="Test Hierarchy",
            nodes=[
                DepartmentNode(id="lead", name="Lead"),
                DepartmentNode(id="a", name="Worker A"),
                DepartmentNode(id="b", name="Worker B"),
                DepartmentNode(id="rev", name="Reviewer"),
            ],
            edges=[
                DepartmentEdge(source="lead", target="a"),
                DepartmentEdge(source="lead", target="b"),
                DepartmentEdge(source="a", target="rev"),
                DepartmentEdge(source="b", target="rev"),
            ],
        )
        g.validate()
        self.assertEqual(g.execution_waves(), [["lead"], ["a", "b"], ["rev"]])
        self.assertEqual(g.terminal_nodes(), ["rev"])

        # Round-trip serialization
        d = g.to_dict()
        self.assertTrue(d["valid"])
        g2 = DepartmentGraph.from_dict(d)
        self.assertEqual(g2.execution_waves(), [["lead"], ["a", "b"], ["rev"]])

    def test_cycle_and_invalid_graph_rejected(self) -> None:
        cyc = DepartmentGraph(
            id="cyc",
            name="Cycle",
            nodes=[DepartmentNode(id="a", name="A"), DepartmentNode(id="b", name="B")],
            edges=[DepartmentEdge(source="a", target="b"), DepartmentEdge(source="b", target="a")],
        )
        with self.assertRaises(ValueError):
            cyc.validate()

        self_loop = DepartmentGraph(
            id="sl",
            name="SelfLoop",
            nodes=[DepartmentNode(id="a", name="A")],
            edges=[DepartmentEdge(source="a", target="a")],
        )
        with self.assertRaises(ValueError):
            self_loop.validate()

    def test_resource_budget_guards_ram_and_vram(self) -> None:
        # Plenty of RAM (24 GiB avail) & VRAM (12 GiB free) -> 3 instances safe
        b_hi = estimate_safe_instances(
            requested_max=4,
            instance_ram_mib=3584,
            instance_vram_mib=3072,
            ram_reserve_mib=3072,
            vram_reserve_mib=1536,
            avail_ram_mib=24576,
            total_ram_mib=32768,
            free_vram_mib=12288,
            total_vram_mib=16384,
        )
        self.assertEqual(b_hi.safe_instances, 3)

        # Tight VRAM (5 GiB free) -> capped safely to 1 instance
        b_tight = estimate_safe_instances(
            requested_max=4,
            instance_ram_mib=3584,
            instance_vram_mib=3072,
            ram_reserve_mib=3072,
            vram_reserve_mib=1536,
            avail_ram_mib=24576,
            total_ram_mib=32768,
            free_vram_mib=5120,
            total_vram_mib=8192,
        )
        self.assertEqual(b_tight.safe_instances, 1)
        self.assertIn("VRAM", b_tight.reason)

        # Remote OpenAI API -> no local RAM/VRAM bottleneck
        b_rem = estimate_safe_instances(requested_max=4, is_remote=True)
        self.assertEqual(b_rem.safe_instances, 4)

    def test_parallel_execution_shared_memory_and_placeholders(self) -> None:
        g = builtin_department_templates()[0]  # lead -> (impl_a || impl_b) -> reviewer
        events: list[dict] = []
        active_lock = threading.Lock()
        active_now = 0
        max_concurrent = 0
        seen_prompts: dict[str, tuple[str, str]] = {}

        def fake_exec(node: DepartmentNode, user_prompt: str, sys_prompt: str, slot_id: int, ctx: dict) -> dict:
            nonlocal active_now, max_concurrent
            with active_lock:
                active_now += 1
                max_concurrent = max(max_concurrent, active_now)
                seen_prompts[node.id] = (sys_prompt, user_prompt)
            try:
                if node.id in ("impl_a", "impl_b"):
                    time.sleep(0.06)
                ctx["on_delta"](f"chunk-{node.id}")
                return {"output": f"RESULT[{node.id}|slot={slot_id}]", "metrics": {"tps": 42.0}}
            finally:
                with active_lock:
                    active_now -= 1

        with tempfile.TemporaryDirectory() as td:
            mem = SharedDepartmentMemory(save_dir=td, namespace="dept_test")
            try:
                res = DepartmentRunner().run(
                    g,
                    "Построить быстрый кэш",
                    executor_fn=fake_exec,
                    shared_memory=mem,
                    max_workers=2,
                    on_event=events.append,
                )
                self.assertEqual(res.status, "done")
                self.assertEqual(res.effective_workers, 2)
                self.assertEqual(max_concurrent, 2)  # impl_a & impl_b truly overlapped!
                self.assertIn("RESULT[lead|slot=", seen_prompts["impl_a"][0])  # {{lead}} interpolated
                self.assertIn("RESULT[impl_a|", seen_prompts["reviewer"][1])
                self.assertIn("RESULT[impl_b|", seen_prompts["reviewer"][1])
                self.assertIn("RESULT[reviewer|", res.final_output)
                self.assertGreaterEqual(mem.stats()["cold_records"], 4)
                # Shared memory recalls outputs for follow-up runs
                recalled = mem.recall("RESULT lead impl_a", top_k=4)
                self.assertTrue(len(recalled) > 0)
            finally:
                mem.close()

        ev_types = [e["type"] for e in events]
        self.assertEqual(ev_types[0], "dept_start")
        self.assertEqual(ev_types[-1], "dept_done")
        self.assertIn("node_delta", ev_types)

    def test_on_success_skip_and_cancel(self) -> None:
        g = DepartmentGraph(
            id="err",
            name="ErrFlow",
            nodes=[DepartmentNode(id="n1", name="First"), DepartmentNode(id="n2", name="Second")],
            edges=[DepartmentEdge(source="n1", target="n2", condition="on_success")],
        )

        def failing_exec(node: DepartmentNode, _u: str, _s: str, _slot: int, _ctx: dict) -> str:
            if node.id == "n1":
                raise RuntimeError("boom")
            return "never"

        res = DepartmentRunner().run(g, "test", executor_fn=failing_exec, max_workers=1)
        self.assertEqual(res.node_results["n1"].status, "error")
        self.assertEqual(res.node_results["n2"].status, "skipped")
        self.assertEqual(res.status, "error")

    def test_model_instance_pool_concurrency_and_eviction(self) -> None:
        created: list[tuple[int, str]] = []
        closed: list[tuple[int, str]] = []

        pool = ModelInstancePool(
            max_instances=2,
            factory=lambda sid, key: (created.append((sid, key)) or (sid, key)),
            closer=lambda w: closed.append(w),
        )
        s1, w1 = pool.acquire("qwen4")
        s2, w2 = pool.acquire("qwen4")
        self.assertEqual(len(created), 2)
        self.assertNotEqual(s1, s2)
        pool.release("qwen4", s1, w1)
        pool.release("qwen4", s2, w2)

        # Warm reuse
        s3, w3 = pool.acquire("qwen4")
        self.assertEqual(len(created), 2)
        pool.release("qwen4", s3, w3)

        # Acquiring a different model_key evicts an idle slot so total live never exceeds max_instances=2
        s4, w4 = pool.acquire("coder")
        self.assertEqual(len(closed), 1)
        pool.release("coder", s4, w4)
        pool.close_all()
        self.assertEqual(len(closed), 3)

    def test_builtin_templates_all_valid(self) -> None:
        templates = builtin_department_templates()
        self.assertGreaterEqual(len(templates), 4)
        self.assertIn("openai", CLOUD_PROVIDER_PRESETS)
        self.assertIn("deepseek", CLOUD_PROVIDER_PRESETS)
        for tpl in templates:
            tpl.validate()
            self.assertGreaterEqual(len(tpl.execution_waves()), 2)

    def test_hard_2gb_ram_1gb_vram_floor_and_runtime_guard(self) -> None:
        self.assertEqual(MIN_SAFE_RAM_RESERVE_MIB, 2048)
        self.assertEqual(MIN_SAFE_VRAM_RESERVE_MIB, 1024)
        # Even if caller passes 0 reserve, hard floor 2048 MiB RAM / 1024 MiB VRAM is enforced!
        b = estimate_safe_instances(
            requested_max=4,
            instance_ram_mib=3072,
            instance_vram_mib=3072,
            ram_reserve_mib=0,
            vram_reserve_mib=0,
            avail_ram_mib=7000,   # (7000 - 2048) // 3072 = 1 slot (not 2!)
            total_ram_mib=16384,
            free_vram_mib=12000,
            total_vram_mib=16384,
        )
        self.assertEqual(b.ram_reserve_mib, 2048)
        self.assertEqual(b.vram_reserve_mib, 1024)
        self.assertEqual(b.safe_instances, 1)

        # Runtime guard rejects spawn if remaining VRAM < 1024 MiB or RAM < 2048 MiB
        ok_vram, msg_vram = check_runtime_headroom(
            need_ram_mib=2048,
            need_vram_mib=3072,
            probe_fn=lambda: (32768, 16384, 8192, 3900),  # 3900 - 3072 = 828 < 1024 -> BLOCKED
        )
        self.assertFalse(ok_vram)
        self.assertIn("VRAM", msg_vram)

        ok_ram, msg_ram = check_runtime_headroom(
            need_ram_mib=3072,
            need_vram_mib=2048,
            probe_fn=lambda: (16384, 4800, 16384, 12000),  # 4800 - 3072 = 1728 < 2048 -> BLOCKED
        )
        self.assertFalse(ok_ram)
        self.assertIn("RAM", msg_ram)

        ok_good, _ = check_runtime_headroom(
            need_ram_mib=3072,
            need_vram_mib=3072,
            probe_fn=lambda: (32768, 10000, 16384, 8000),
        )
        self.assertTrue(ok_good)

    def test_hybrid_local_and_cloud_run_in_parallel_sharing_memory(self) -> None:
        # Even when local hardware only allows 1 local slot, a cloud employee runs concurrently alongside it!
        g = DepartmentGraph(
            id="hybrid",
            name="Hybrid",
            max_parallel_instances=1,
            shared_memory_enabled=True,
            nodes=[
                DepartmentNode(id="loc", name="Local Qwen", model_scope="local", model_key="default"),
                DepartmentNode(
                    id="cld",
                    name="Cloud GPT",
                    model_scope="cloud",
                    model_key="cloud:direct",
                    cloud_provider="openai",
                    cloud_model_id="gpt-4o-mini",
                ),
                DepartmentNode(id="merge", name="Merger", model_scope="local", model_key="default"),
            ],
            edges=[
                DepartmentEdge(source="loc", target="merge"),
                DepartmentEdge(source="cld", target="merge"),
            ],
        )
        active = 0
        peak = 0
        lock = threading.Lock()

        def exec_fn(node: DepartmentNode, _u: str, _s: str, slot_id: int, _ctx: dict) -> dict:
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            try:
                if node.id in ("loc", "cld"):
                    time.sleep(0.06)
                return {"output": f"DONE_{node.id}_{node.model_scope}_slot{slot_id}"}
            finally:
                with lock:
                    active -= 1

        mem = SharedDepartmentMemory(save_dir=None, namespace="hybrid_mem")
        try:
            res = DepartmentRunner().run(g, "Hybrid task", executor_fn=exec_fn, shared_memory=mem, max_workers=1)
            self.assertEqual(res.status, "done")
            self.assertEqual(peak, 2)  # Local + Cloud overlapped truly in parallel!
            self.assertEqual(mem.stats()["cold_records"], 3)
        finally:
            mem.close()

    def test_pool_runtime_guard_evicts_idle_instead_of_violating_floor(self) -> None:
        closed: list[tuple[int, str]] = []
        pool = ModelInstancePool(
            max_instances=3,
            factory=lambda sid, key: (sid, key),
            closer=lambda w: closed.append(w),
            can_spawn_fn=lambda _k: (False, "RAM guard"),
        )
        s1, w1 = pool.acquire("model_a")
        pool.release("model_a", s1, w1)
        # Spawning a different model when headroom is tight evicts idle model_a instead of holding 2 models in RAM!
        s2, w2 = pool.acquire("model_b")
        self.assertEqual(len(closed), 1)
        pool.release("model_b", s2, w2)
        pool.close_all()
        self.assertEqual(len(closed), 2)

    def test_compute_slot_ram_cap_and_recommended_timeout(self) -> None:
        # Abundant RAM (22 GiB free) with 2 workers -> lifts cap to 6144 MiB (eliminates VirtualUnlock thrashing)
        self.assertEqual(compute_slot_ram_cap_mib(22528, effective_workers=2), 6144)
        # Medium RAM (11 GiB free) with 2 workers -> (11264 - 2048 - 1024) // 2 = 4096 MiB
        self.assertEqual(compute_slot_ram_cap_mib(11264, effective_workers=2), 4096)
        # Tight RAM (6 GiB free) with 2 workers -> respects >=2048 MiB floor
        self.assertLessEqual(compute_slot_ram_cap_mib(6144, effective_workers=2), 2560)
        # Even if caller passes ram_reserve_mib=0, 2048 MiB floor still applies!
        self.assertEqual(compute_slot_ram_cap_mib(7168, effective_workers=1, ram_reserve_mib=0), 4608)
        # Safe timeouts for long code-gen turns
        self.assertGreaterEqual(recommended_department_timeout(1024, 2), 420.0)
        self.assertGreater(recommended_department_timeout(2048, 3), recommended_department_timeout(512, 1))

    def test_extract_artifact_contract_and_runner_injection(self) -> None:
        html_out = (
            '<div id="catalogGrid" class="grid catalog-grid">'
            '<aside id="cartDrawer" class="cart-drawer open"></aside>'
            '<div id="profileModal" class="modal hidden"></div></div>'
        )
        js_out = (
            'window.CATALOG_DATA = [{ id: "g1", title: "Cyber", price: 1490, sampleKey: "CYBR-1234" }];\n'
            'function renderCart() { return true; }\n'
        )
        css_out = "#cartDrawer, .cart-drawer { background: #0d1117; color: #ffffff; }\n.modal.open { display: flex; }"
        py_out = "class StoreEngine:\n    pass\ndef build_index():\n    return 1\n"

        c_html = extract_artifact_contract(html_out)
        self.assertIn("#catalogGrid", c_html["html_ids"])
        self.assertIn("#cartDrawer", c_html["html_ids"])
        self.assertIn(".cart-drawer", c_html["html_classes"])
        self.assertIn(".modal", c_html["html_classes"])

        c_js = extract_artifact_contract(js_out)
        self.assertIn("window.CATALOG_DATA", c_js["js_symbols"])
        self.assertIn("renderCart()", c_js["js_symbols"])
        self.assertIn("sampleKey", c_js["data_keys"])

        c_css = extract_artifact_contract(css_out)
        self.assertIn("#cartDrawer", c_css["css_selectors"])
        self.assertIn(".cart-drawer", c_css["css_selectors"])
        self.assertNotIn("#0d1117", c_css["css_selectors"])

        c_py = extract_artifact_contract(py_out)
        self.assertEqual(c_py["py_symbols"], ["StoreEngine", "build_index"])
        self.assertIn("HTML #id:", format_artifact_contract(c_html))

        # Verify DepartmentRunner auto-records contract:{id} and injects it + compresses huge upstream
        g = DepartmentGraph(
            id="contract_dag",
            name="Contract Test",
            nodes=[
                DepartmentNode(id="html_node", name="HTML"),
                DepartmentNode(id="css_node", name="CSS"),
            ],
            edges=[DepartmentEdge(source="html_node", target="css_node")],
        )
        seen_css_prompt = ""
        huge_html = html_out + ("\n<!-- pad -->" * 500) + '\n<footer id="siteFooter"></footer>'

        def exec_fn(node: DepartmentNode, user_p: str, _sys_p: str, _slot: int, _ctx: dict) -> str:
            nonlocal seen_css_prompt
            if node.id == "html_node":
                return huge_html
            seen_css_prompt = user_p
            return ".cart-drawer { display: block; }"

        mem = SharedDepartmentMemory(save_dir=None, namespace="contract_mem")
        try:
            res = DepartmentRunner().run(g, "Build site", executor_fn=exec_fn, shared_memory=mem, max_workers=1)
            self.assertEqual(res.status, "done")
            stored_contract = mem.get_fact("contract:html_node")
            self.assertIsInstance(stored_contract, dict)
            self.assertIn("#siteFooter", stored_contract["html_ids"])
            self.assertIn("Авто-контракт артефакта", seen_css_prompt)
            self.assertIn(".cart-drawer", seen_css_prompt)
            self.assertIn("сжато", seen_css_prompt)
            self.assertLess(len(seen_css_prompt), len(huge_html))
        finally:
            mem.close()

    def test_generate_with_auto_continue_kv_and_fallback(self) -> None:
        class FakeKVSession:
            ready = {"kv_continue_v1": True}
            config = type("Cfg", (), {"context": 4096, "reuse": True})()

            def __init__(self) -> None:
                self.calls: list[dict] = []

            def generate(self, prompt: str, **kw):
                self.calls.append({"prompt": prompt, **kw})
                idx = len(self.calls)
                if idx == 1:
                    return {
                        "output": "part1-",
                        "input_tokens": 200,
                        "generated_tokens": 100,
                        "decode_ms": 5000.0,
                        "ttft_ms": 400.0,
                        "host_peak_ws_bytes": 3 * 1024**3,
                        "finish_reason": "length",
                    }
                if idx == 2:
                    return {
                        "output": "part2-",
                        "input_tokens": 1,
                        "generated_tokens": 100,
                        "decode_ms": 5000.0,
                        "ttft_ms": 20.0,
                        "host_peak_ws_bytes": 3 * 1024**3,
                        "finish_reason": "length",
                    }
                return {
                    "output": "part3-END",
                    "input_tokens": 1,
                    "generated_tokens": 50,
                    "decode_ms": 2500.0,
                    "ttft_ms": 20.0,
                    "host_peak_ws_bytes": 3 * 1024**3,
                    "finish_reason": "stop",
                }

        kv_sess = FakeKVSession()
        out = generate_with_auto_continue(kv_sess, "Write full app", max_tokens=100, max_continuations=3)
        self.assertEqual(out["output"], "part1-part2-part3-END")
        self.assertEqual(len(kv_sess.calls), 3)
        self.assertTrue(kv_sess.calls[1]["continue_last"])
        self.assertFalse(kv_sess.calls[1]["reset"])
        self.assertTrue(kv_sess.calls[2]["continue_last"])
        self.assertEqual(out["metrics"]["continuations_used"], 2)
        self.assertTrue(out["metrics"]["kv_continue_used"])
        self.assertEqual(out["metrics"]["finish_reason"], "stop")
        self.assertEqual(out["metrics"]["generated_tokens"], 250)

        # Fallback session without kv_continue_v1 trims duplicate seam overlap
        class FakePlainSession:
            ready = {}
            config = type("Cfg", (), {"context": 4096, "reuse": False})()

            def __init__(self) -> None:
                self.n = 0

            def generate(self, prompt: str, **kw):
                self.n += 1
                if self.n == 1:
                    return {"output": "function renderCart() { const x = 1;", "generated_tokens": 20, "decode_ms": 1000.0, "finish_reason": "length"}
                return {"output": "const x = 1; return x; }", "generated_tokens": 10, "decode_ms": 500.0, "finish_reason": "stop"}

        fb = generate_with_auto_continue(FakePlainSession(), "Write JS", max_tokens=64, max_continuations=2)
        self.assertEqual(fb["output"], "function renderCart() { const x = 1; return x; }")
        self.assertFalse(fb["metrics"]["kv_continue_used"])
        self.assertEqual(fb["metrics"]["continuations_used"], 1)

    def test_pool_prewarm_async_and_guard(self) -> None:
        created: list[int] = []
        closed: list[int] = []

        def factory(sid: int, _key: str):
            time.sleep(0.03)
            created.append(sid)
            return sid

        pool = ModelInstancePool(max_instances=2, factory=factory, closer=lambda w: closed.append(w))
        threads = pool.prewarm_async("qwen4", target_slots=2)
        self.assertEqual(len(threads), 2)
        for t in threads:
            t.join(timeout=2.0)
        self.assertEqual(len(created), 2)

        # Both acquisitions hit already-warm slots (no extra spawns!)
        s1, w1 = pool.acquire("qwen4")
        s2, w2 = pool.acquire("qwen4")
        self.assertEqual(len(created), 2)
        pool.release("qwen4", s1, w1)
        pool.release("qwen4", s2, w2)
        pool.close_all()
        self.assertEqual(len(closed), 2)

        # Guarded prewarm must NEVER exceed safe RAM/VRAM floor
        created2: list[int] = []
        pool_guarded = ModelInstancePool(
            max_instances=3,
            factory=lambda sid, _k: (created2.append(sid) or sid),
            can_spawn_fn=lambda _k: (False, "RAM guard"),
        )
        t_list = pool_guarded.prewarm_async("qwen4", target_slots=3)
        for t in t_list:
            t.join(timeout=2.0)
        self.assertEqual(len(created2), 1)
        pool_guarded.close_all()

        # Node auto_continue round-trip
        n = DepartmentNode.from_dict({"id": "c1", "name": "Coder", "auto_continue": False, "max_continuations": 4})
        self.assertFalse(n.auto_continue)
        self.assertEqual(n.max_continuations, 4)

    def test_recall_dedup_and_context_exceeded_resilience(self) -> None:
        mem = SharedDepartmentMemory(save_dir=None, namespace="dedup_mem")
        try:
            mem.record("p1", "Catalog", "Data", "window.CATALOG_DATA = [{ id: 'g1', sampleKey: 'AAA' }];", run_id="r1")
            mem.record("p2", "Other", "Note", "Дополнительный факт о доставке за 5 секунд.", run_id="r1")
            r_all = mem.recall("CATALOG_DATA доставка", top_k=4)
            self.assertIn("CATALOG_DATA", r_all)
            r_dedup = mem.recall("CATALOG_DATA доставка", top_k=4, exclude_node_ids={"p1"})
            self.assertNotIn("node:p1", r_dedup)
            self.assertIn("доставке", r_dedup)
        finally:
            mem.close()

        # Verify generate_with_auto_continue proactively compacts huge prompt & survives context_exceeded
        class TightCtxSession:
            def __init__(self) -> None:
                self.ready = {"kv_continue_v1": True}
                self.config = type("Cfg", (), {"context": 1024, "reuse": True})()
                self.calls = 0

            def generate(self, prompt: str, **kw):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("EngineError: context_exceeded")
                return {
                    "output": f"OK_LEN={len(prompt)}",
                    "input_tokens": 300,
                    "generated_tokens": 12,
                    "decode_ms": 600.0,
                    "finish_reason": "stop",
                }

        sess = TightCtxSession()
        huge_prompt = "HEADER " + ("x" * 12000) + " TAIL"
        out = generate_with_auto_continue(sess, huge_prompt, max_tokens=256)
        self.assertEqual(sess.calls, 2)
        self.assertTrue(out["output"].startswith("OK_LEN="))
        self.assertLess(int(out["output"].split("=")[1]), 2000)


if __name__ == "__main__":
    unittest.main()
