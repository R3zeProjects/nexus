"""Independent v0.7.4 side-by-side: reject cache hits, wrong precision and mismatched responses."""

import runpy
import unittest
from pathlib import Path


class TestStockCPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "benchmarks/engine_cpu/stock.py"
        cls.api = runpy.run_path(str(path))

    def test_strict_worker_profile(self):
        verify = self.api["check_ready"]
        ready = {
            "event": "ready",
            "product": "nexus-engine",
            "backend": "CPU",
            "flow_protocol": 2,
            "threads": 1,
            "threads_batch": 1,
            "weight_only": "fused",
            "reuse": False,
            "repack": False,
            "requested_k_cache": "f32",
            "requested_v_cache": "f32",
        }
        verify(ready, "A", "fused")
        for field, wrong in (
            ("backend", "Vulkan"),
            ("threads_batch", 2),
            ("threads", 4),
            ("weight_only", "off"),
            ("requested_k_cache", "f16"),
            ("reuse", True),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify({**ready, field: wrong}, "A", "fused")

    def test_no_hidden_reuse(self):
        verify = self.api["check_reply"]
        row = {
            "event": "result",
            "id": 2,
            "token_ids": [2501, 263],
            "output": " upon a",
            "input_tokens": 2,
            "generated_tokens": 2,
            "finish_reason": "length",
            "generator_calls": 1,
            "reused_tokens": 0,
            "prompt_tokens_evaluated": 2,
        }
        verify(row, "A", 2, 2, 2)
        for field, wrong in (
            ("id", 1),
            ("input_tokens", 4),
            ("finish_reason", "stop"),
            ("generator_calls", 0),
            ("reused_tokens", 1),
            ("token_ids", []),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify({**row, field: wrong}, "A", 2, 2, 2)

    def test_quality_mismatch_never_passes(self):
        exact = self.api["parity"]
        result = {"ids": [471, 22049], "output": " was ..."}
        self.assertTrue(exact([result, result], [471, 22049]))
        for wrong in ({"ids": [471, 2211]}, {"output": " was"}):
            self.assertFalse(exact([result, {**result, **wrong}], [471, 22049]))
        self.assertFalse(exact([result, result], [471, 2211]))


if __name__ == "__main__":
    unittest.main()
