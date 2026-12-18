"""Tests for multi-instance Department Mode DAG orchestrator, shared memory & resource pool."""
from __future__ import annotations

import tempfile
import threading
import time
import unittest

from nexus_simple.runtimes import (
    DepartmentEdge,
    DepartmentGraph,
    DepartmentNode,
    DepartmentRunner,
    ModelInstancePool,
    SharedDepartmentMemory,
    builtin_department_templates,
    estimate_safe_instances,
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
        self.assertGreaterEqual(len(templates), 3)
        for tpl in templates:
            tpl.validate()
            self.assertGreaterEqual(len(tpl.execution_waves()), 2)


if __name__ == "__main__":
    unittest.main()
