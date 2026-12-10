"""Unit and CUDA verification tests for nexus-simple v0.4.0 Titan 120B Engine."""

from __future__ import annotations

import unittest

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class Titan120BTest(unittest.TestCase):
    def test_01_nf2_and_ternary_packing_compression(self) -> None:
        from nexus_simple import pack, parse_spec
        from nexus_simple.runtimes.packed_layers import PackedLinear, module_tensor_bytes

        cfg_nf2 = parse_spec("titan_120b")
        cfg_ter = parse_spec("titan_ternary")
        self.assertEqual(cfg_nf2.quant_bits, 2)
        self.assertEqual(cfg_ter.quant_scheme, "ternary")
        self.assertEqual(parse_spec("120b:dq").quant_bits, 2)

        lin = nn.Linear(1024, 1024, bias=False)
        fp16_bytes = lin.weight.numel() * 2
        pl_nf2 = PackedLinear.from_linear(lin, bits=2, group_size=128, scheme="nf2", double_quant=True)
        pl_ter = PackedLinear.from_linear(lin, bits=2, group_size=128, scheme="ternary", double_quant=True)

        # 2-bit + DQ should be >7x smaller than FP16 (2.125 bpw vs 16 bpw)
        self.assertGreater(fp16_bytes / module_tensor_bytes(pl_nf2), 7.0)
        self.assertGreater(fp16_bytes / module_tensor_bytes(pl_ter), 7.0)

        x = torch.randn(4, 1024)
        y_ref = lin(x)
        y_nf2 = pl_nf2(x)
        y_ter = pl_ter(x)
        self.assertEqual(y_nf2.shape, y_ref.shape)
        self.assertEqual(y_ter.shape, y_ref.shape)
        self.assertTrue(torch.isfinite(y_nf2).all())
        self.assertTrue(torch.isfinite(y_ter).all())
        # Cosine similarity should remain strongly positive even at 2-bit
        cos_nf2 = torch.nn.functional.cosine_similarity(y_ref.flatten(), y_nf2.flatten(), dim=0).item()
        self.assertGreater(cos_nf2, 0.85)

        m = nn.Sequential(nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 512))
        packed_m = pack(m, "titan_120b")
        self.assertTrue(any(isinstance(mod, PackedLinear) for mod in packed_m.modules()))

    def test_02_hybrid_resident_streamer(self) -> None:
        from nexus_simple import HybridResidentStreamer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        layers = nn.ModuleList([nn.Sequential(nn.Linear(256, 256), nn.SiLU()) for _ in range(8)])
        x = torch.randn(2, 256, device=device)

        with torch.inference_mode():
            ref = x
            for layer in layers:
                layer.to(device)
                ref = layer(ref)

            # Force half resident, half streamed (~1.5 MB budget for 8 layers of ~0.25 MB)
            streamer = HybridResidentStreamer(layers, device=device, max_vram_gb=0.001, max_ram_gb=4.0)
            out = x
            for layer in layers:
                out = layer(out)

        self.assertTrue(torch.allclose(ref, out, atol=1e-4))
        self.assertGreater(streamer.stats["stream_loads"], 0)
        streamer.detach()

    def test_03_moe_expert_cache(self) -> None:
        from nexus_simple import MoEExpertCache

        device = "cuda" if torch.cuda.is_available() else "cpu"
        cache = MoEExpertCache(device=device, max_vram_gb=0.001)
        for e in range(8):
            cache.register_expert(0, e, nn.Linear(128, 128, bias=False))

        x = torch.randn(2, 4, 128, device=device)
        idx = torch.tensor([[[0, 1], [0, 2], [1, 2], [0, 1]], [[0, 1], [0, 1], [2, 3], [0, 1]]], device=device)
        w = torch.full((2, 4, 2), 0.5, device=device)

        with torch.inference_mode():
            y1 = cache.forward_topk(0, x, idx, w)
            y2 = cache.forward_topk(0, x, idx, w)

        self.assertEqual(y1.shape, x.shape)
        self.assertTrue(torch.allclose(y1, y2, atol=1e-5))
        st = cache.stats()
        self.assertGreater(st["hits"], 0)

    def test_04_speculative_decoder_lossless(self) -> None:
        from nexus_simple import SpeculativeDecoder

        vocab = 32
        torch.manual_seed(0)
        emb = nn.Embedding(vocab, 16)
        proj = nn.Linear(16, vocab)

        def target_fn(ids: torch.Tensor) -> torch.Tensor:
            return proj(emb(ids))

        # Identical draft -> 100% acceptance -> gamma+1 tokens per single target pass!
        dec = SpeculativeDecoder(target_fn, target_fn, gamma=5, temperature=0.0)
        prompt = torch.tensor([[1, 2, 3]])
        out = dec.generate(prompt, max_new_tokens=12)
        self.assertEqual(out.shape, (1, 15))
        self.assertEqual(dec.stats["target_calls"], 2)  # 12 tokens in only 2 target passes (6x fewer!)

        # Verify exact match with standard autoregressive decoding
        ref = prompt
        with torch.inference_mode():
            for _ in range(12):
                nxt = target_fn(ref)[:, -1, :].argmax(dim=-1, keepdim=True)
                ref = torch.cat([ref, nxt], dim=-1)
        self.assertTrue(torch.equal(out, ref))

    def test_04b_speculative_decoder_greedy_divergent_first_token_exact_match(self) -> None:
        from nexus_simple import SpeculativeDecoder

        vocab = 64
        torch.manual_seed(7)
        t_emb = nn.Embedding(vocab, 16)
        t_proj = nn.Linear(16, vocab)
        d_emb = nn.Embedding(vocab, 16)
        d_proj = nn.Linear(16, vocab)

        def target_fn(ids: torch.Tensor) -> torch.Tensor:
            return t_proj(t_emb(ids))

        def draft_fn(ids: torch.Tensor) -> torch.Tensor:
            # Force draft to diverge right on the very first token and also emit wrong predictions later
            out = d_proj(d_emb(ids))
            first_t = target_fn(ids)[:, -1, :].argmax(dim=-1)
            wrong = (first_t + 7) % vocab
            out[:, -1, :] = -100.0
            out[torch.arange(ids.shape[0]), -1, wrong] = 100.0
            return out

        dec = SpeculativeDecoder(target_fn, draft_fn, gamma=5, temperature=0.0)
        prompt = torch.tensor([[3, 9, 12]])
        spec_out = dec.generate(prompt, max_new_tokens=10)

        ref = prompt
        with torch.inference_mode():
            for _ in range(10):
                nxt = target_fn(ref)[:, -1, :].argmax(dim=-1, keepdim=True)
                ref = torch.cat([ref, nxt], dim=-1)

        self.assertTrue(torch.equal(spec_out, ref))
        self.assertEqual(dec.stats["accepted_tokens"], 0)
        self.assertEqual(dec.stats["target_calls"], 10)

    def test_05_estimate_120b_plan(self) -> None:
        from nexus_simple import estimate_120b_plan

        dense = estimate_120b_plan(total_params_b=120.0, bits_per_weight=2.125, vram_budget_gb=13.5, ram_budget_gb=26.0)
        moe = estimate_120b_plan(total_params_b=120.0, active_params_b=12.0, bits_per_weight=2.125, vram_budget_gb=13.5, ram_budget_gb=26.0)
        self.assertEqual(dense["disk_overflow_layers"], 0)  # 31.8 GB fits in 13.5 + 26 GB!
        self.assertGreater(dense["est_speculative_tok_s"], dense["est_base_tok_s"] * 2.5)
        self.assertGreater(moe["est_base_tok_s"], dense["est_base_tok_s"] * 5.0)


if __name__ == "__main__":
    unittest.main()
