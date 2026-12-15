"""Deterministic runner checks with invented measurements, never runs a benchmark."""
import copy
import json
import unittest

import run


def fixture(index=0, screen=False):
    name, cols, rows, lanes, requests = run.SHAPES[index]
    counter = {
        "cpu": 6, "cpu_ticks": [0] * 8, "thread_schedstat": [0] * 3,
        "minor_faults": 0, "major_faults": 0, "voluntary_cs": 0, "involuntary_cs": 0,
        "shared_peak_rss_kib": 100,
    }
    events = ("screen",) if screen else run.TIMED_EVENTS
    data = []
    i = 0
    for role in events:
        # A/A is identical. A/B differs without pushing CPU/wall below 0.9.
        b = 8. if role == "AB" else 10.
        data.append({
            "role": role, "first": "AB" if i % 2 == 0 else "BA",
            "a": [[10.5, 10.]] * 8, "b": [[b * 1.05, b]] * 8,
        })
        if role == "AB":
            i += 1
    return {
        "tensor": name, "event": "screen" if screen else "confirm",
        "columns": cols, "rows": rows, "verified_words_per_call": rows,
        "store_limit": 1 << 20, "store_held_peak": 1 << 20,
        "simd_rows": 0 if screen else lanes, "window_requests": 0 if screen else requests,
        "packed_scratch_high": 0 if screen else 80, "scalar_blocks": (rows - lanes) * cols // 32,
        "before": counter, "after": copy.deepcopy(counter), "pairs": data,
    }


PLAN = json.loads((run.HERE / "preregistration.json").read_text(encoding="utf-8"))


class ControlTest(unittest.TestCase):
    def test_schedule_and_screen(self):
        run.verify_plan(PLAN)
        self.assertEqual(len(run.TIMED_EVENTS), 23)
        q = fixture(screen=True)
        s = run.summarize(q, run.SHAPES[0], 0, 6, PLAN, True)
        self.assertTrue(s["qualifies"])
        q["pairs"][0]["b"] = [[13., 12.5]] * 8
        self.assertFalse(run.summarize(q, run.SHAPES[0], 0, 6, PLAN, True)["qualifies"])

    def test_ffn_gate_and_stable_pair_count(self):
        q = fixture(2)
        s = run.summarize(q, run.SHAPES[2], 2, 6, PLAN)
        self.assertEqual(s["paired_count"], 16)
        self.assertGreater(s["paired_lower_if_noise_admitted"]["block_resampling_lower"], 0)
        self.assertTrue(s["qualifies"])
        for row in q["pairs"]:
            if row["role"] == "AB":
                row["b"] = [[9.5, 9.]] * 8
        s = run.summarize(q, run.SHAPES[2], 2, 6, PLAN)
        self.assertIn("FFN median-CPU reduction", s["effect_gate_failures"])
        self.assertFalse(s["qualifies"])

    def test_noise_overrides_positive_effect(self):
        q = fixture(2)
        next(r for r in q["pairs"] if r["role"] == "between")["b"] = [[12.5, 12.]] * 8
        s = run.summarize(q, run.SHAPES[2], 2, 6, PLAN)
        self.assertFalse(s["qualifies"])
        self.assertIn("between A/A #3", s["noise"]["failures"])
        self.assertIsNone(s["paired_lower_if_noise_admitted"])

    def test_drift_and_cpu_wall(self):
        q = fixture()
        for row in q["pairs"]:
            if row["role"] == "after":
                row["a"] = row["b"] = [[13., 12.5]] * 8
        q["pairs"][3]["b"] = [[20., 8.]] * 8
        s = run.summarize(q, run.SHAPES[0], 0, 6, PLAN)
        self.assertIn("pre/post A/A median drift", s["noise"]["failures"])
        self.assertIn("aggregate CPU/wall", s["noise"]["failures"])

    def test_invalid_pair_order_and_affinity(self):
        q = fixture()
        q["pairs"][3]["first"] = "AB"
        with self.assertRaisesRegex(ValueError, "order not balanced"):
            run.summarize(q, run.SHAPES[0], 0, 6, PLAN)
        q = fixture()
        q["after"]["cpu"] = 0
        with self.assertRaisesRegex(ValueError, "affinity"):
            run.summarize(q, run.SHAPES[0], 0, 6, PLAN)

    def test_attn_regression(self):
        q = fixture()
        for row in q["pairs"]:
            if row["role"] == "AB":
                row["b"] = [[11.3, 11.]] * 8
        s = run.summarize(q, run.SHAPES[0], 0, 6, PLAN)
        self.assertIn("attn median-CPU regression", s["effect_gate_failures"])


if __name__ == "__main__":
    unittest.main()
