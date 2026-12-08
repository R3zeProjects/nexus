"""Bit-exactness and fallback tests for the optional fused Triton NF3 dequant kernel."""
import os
import unittest

import torch

from nexus_simple.runtimes import packed_layers as PL


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TritonNF3Tests(unittest.TestCase):
    def _roundtrip(self, dt, rows, cols, gs):
        torch.manual_seed(rows + cols)
        w = torch.randn(rows, cols, device="cuda") * 0.03
        q, sc, _, oc, g = PL._quantize_rows(w, 3, gs, scheme="nf3")
        fast = PL._dequantize_rows(q, sc, None, 3, oc, g, dt, scheme="nf3")
        old = PL._NF3_TRITON_STATE[0]
        PL._NF3_TRITON_STATE[0] = False
        try:
            ref = PL._dequantize_rows(q, sc, None, 3, oc, g, dt, scheme="nf3")
        finally:
            PL._NF3_TRITON_STATE[0] = old
        return fast, ref

    def test_kernel_matches_fallback_bit_exact(self):
        for dt in (torch.bfloat16, torch.float16, torch.float32):
            for rows, cols, gs in ((37, 200, 64), (5, 64, 64), (130, 1000, 128), (1, 2048, 64), (300, 72, 24)):
                fast, ref = self._roundtrip(dt, rows, cols, gs)
                self.assertEqual(tuple(fast.shape), (rows, cols))
                self.assertTrue(torch.equal(fast, ref), (dt, rows, cols, gs))

    def test_env_switch_disables_kernel(self):
        old_state, old_env = PL._NF3_TRITON_STATE[0], os.environ.get("NEXUS_NO_TRITON")
        try:
            os.environ["NEXUS_NO_TRITON"] = "1"
            PL._NF3_TRITON_STATE[0] = None
            self.assertFalse(PL._nf3_triton_ok())
        finally:
            PL._NF3_TRITON_STATE[0] = old_state
            if old_env is None:
                os.environ.pop("NEXUS_NO_TRITON", None)
            else:
                os.environ["NEXUS_NO_TRITON"] = old_env


if __name__ == "__main__":
    unittest.main()
