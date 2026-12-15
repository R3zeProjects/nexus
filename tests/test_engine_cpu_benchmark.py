"""E-PERF-METHOD: fail closed on invalid or non-comparable measurements."""

import json
import os
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks/engine_cpu/run.py"


class TestCPUProtocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api = runpy.run_path(str(SCRIPT))

    def test_paired_order(self):
        order = self.api["pair_order"]
        self.assertEqual(list(order(4)), ["AB", "BA", "AB", "BA"])
        for count in (0, 1, 3, -2):
            with self.assertRaises(ValueError):
                list(order(count))

    def test_single_prediction_has_no_decode_rate(self):
        sample = {"prefill_ns": 10_000_000, "decode_ns": None}
        self.assertEqual(self.api["rates"](sample, 5, 1), {"prefill_tps": 500.0, "decode_tps": None})
        sample["decode_ns"] = 20_000_000
        self.assertEqual(self.api["rates"](sample, 5, 4)["decode_tps"], 150.0)
        for bad in (0, -1, None, False):
            with self.assertRaises(ValueError):
                self.api["rates"]({**sample, "decode_ns": bad}, 5, 4)

    def test_no_invented_zeroes(self):
        stats = self.api["stats"]
        self.assertEqual(stats([None, None]), {"n": 0, "p50": None, "p95": None})
        self.assertEqual(stats([1, 0, 2, 8, None]), {"n": 4, "p50": 1.5, "p95": 8})

    def test_common_history_and_bit_exact_scores(self):
        compare = self.api["compare"]
        row = {"ids": [3, 5], "logits_sha256": "a" * 64}
        compare(row, row)
        with self.assertRaisesRegex(ValueError, "ID"):
            compare(row, {"ids": [3, 4], "logits_sha256": "b" * 64})
        with self.assertRaisesRegex(ValueError, "logits"):
            compare(row, {**row, "logits_sha256": "b" * 64})

    def test_thread_affinity_and_cli_checks(self):
        validate = self.api["validate"]
        row = {
            "cpu": 2,
            "threads_before": 1,
            "threads_after": 1,
            "mode": "cold",
            "ids": [1],
            "logits": [0, 0x3F800000],
            "prefill_ns": 1,
            "decode_ns": None,
            "request_ns": 2,
            "open_ns": 1,
            "open_bytes": 4,
            "prefill_bytes": 4,
            "decode_bytes": 0,
            "read_bytes": None,
            "vmhwm_bytes": 4096,
        }
        args = (2, "cold", 1, [1], 2)
        clean = validate(row.copy(), *args)
        self.assertNotIn("logits", clean)
        self.assertIsNone(clean["decode_tps"])
        self.assertIsNone(clean["read_bytes"])
        for key, bad in (
            ("cpu", 3),
            ("threads_before", 2),
            ("threads_after", 0),
            ("mode", "warm"),
            ("ids", [0]),
            ("logits", [9]),
            ("logits", [0, 0x7F800000]),
            ("open_ns", None),
            ("vmhwm_bytes", -1),
            ("read_bytes", -1),
            ("decode_ns", 1),
            ("request_ns", 0),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate({**row, key: bad}, *args)

    def test_bad_trained_pin_before_transform(self):
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "unexpected.gguf"
            image.write_bytes(b"not the pinned 15M GGUF")
            with self.assertRaisesRegex(ValueError, "15M"):
                self.api["models"](Path(tmp), 2, image)


@unittest.skipUnless(os.environ.get("NEXUS_PERF_BUILD"), "requires a native Release build")
class TestCPUEntryPoint(unittest.TestCase):
    def run_bench(self, *args):
        return subprocess.run(
            [sys.executable, "-IB", SCRIPT, "--build", os.environ["NEXUS_PERF_BUILD"], "--pairs", "2", *args],
            capture_output=True,
            check=False,
            text=True,
            timeout=120,
        )

    def test_all_layouts_and_warm_cold(self):
        command = self.run_bench()
        self.assertEqual(command.returncode, 0, command.stderr)
        report = json.loads(command.stdout)
        self.assertEqual(len(report["cases"]), 5)
        for case in report["cases"]:
            self.assertEqual(len(case["rows"]), 8)
            self.assertEqual(case["quality"]["ids"], [260, 260])
            self.assertEqual(len({r["logits_sha256"] for r in case["rows"]}), 1)
            for role in ("A", "B"):
                for mode in ("cold", "warm"):
                    self.assertEqual(case["summary"][role][mode]["decode_tps"]["n"], 2)

    def test_identical_input_and_one_step(self):
        command = self.run_bench(
            "--baseline-build", os.environ["NEXUS_PERF_BUILD"], "--quant", "2", "--steps", "1"
        )
        self.assertEqual(command.returncode, 0, command.stderr)
        case = json.loads(command.stdout)["cases"][0]
        self.assertEqual(case["models"]["A"], case["models"]["B"])
        for row in case["rows"]:
            self.assertIsNone(row["decode_ns"])
            self.assertIsNone(row["decode_tps"])

    def test_bad_worker_and_small_window_fail_without_report(self):
        for args in (("--worker", sys.executable), ("--window-bytes", "83")):
            result = self.run_bench("--quant", "2", *args)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(result.stdout)


if __name__ == "__main__":
    unittest.main()
