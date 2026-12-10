"""Run in the actual patched Nexus checkout; optional hardware jobs are marked."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nexus_simple import NexusMemory, VectorMemoryIndex, VectorDBConfig, EmbedderConfig
from nexus_simple.local_llm import LocalLLMClient, LocalLLMReply
from nexus_simple.context.tiered_store import HotColdContextManager


class Integration(unittest.TestCase):
    def test_reopen_upsert_delete_and_compact(self):
        with tempfile.TemporaryDirectory() as tmp:
            for rows in (0,7):
                cfg = VectorDBConfig(backend='sqlite', db_path=str(Path(tmp)/f'{rows}.db'),vector_block_rows=rows)
                emb = EmbedderConfig(provider='hash_offline',dim=32)
                idx = VectorMemoryIndex(cfg,emb)
                try:
                    idx.add_many([(i,'s',f'unit {i} status') for i in range(50)])
                    idx.search('unit 18');idx.add_many([(18,'s','needle code')]);idx.delete_turns(range(18));idx.compact()
                    before=idx.search('needle code',1);self.assertEqual(before[0].turn_id,18)
                finally:idx.close()
                idx=VectorMemoryIndex(cfg,emb)
                try:self.assertEqual(idx.search('needle code',1)[0].turn_id,18);self.assertEqual(idx.record_count(),32)
                finally:idx.close()

    def test_cold_search_and_reopen(self):
        with tempfile.TemporaryDirectory() as tmp:
            db=str(Path(tmp)/'cold.db');c=HotColdContextManager(db)
            try:
                c.record_cold_many([(f'Common sensor {i} in rack','unit',str(i)) for i in range(100)])
                c.record_cold('Rare Photon77 module is amber.',source='correct');before=c.search_cold('Photon77 module')
                self.assertEqual(before[0][1].source,'correct')
            finally:c.close()
            c=HotColdContextManager(db)
            try:self.assertEqual(c.search_cold('Photon77 module'),before)
            finally:c.close()

    def test_single_pass_budget_and_cache(self):
        with NexusMemory(embed_provider='hash_offline',use_bpcn=False) as mem:
            mem.ingest('Alpha and Beta diagnostic manuals.')
            with patch.object(LocalLLMClient,'chat',return_value=LocalLLMReply('UNKNOWN',5,1,1)) as call:
                self.assertEqual(mem.ask('Which manual mentions Gamma?',cold_retry_policy='never')['llm_calls'],1)
                self.assertEqual(mem.ask('Which manual mentions Gamma?',cold_retry_policy='never')['llm_calls'],0)
                self.assertEqual(call.call_count,1)

    def test_hnsw_if_installed(self):
        try:import faiss
        except ImportError:self.skipTest('install .[faiss]')
        idx=VectorMemoryIndex(VectorDBConfig(backend='faiss_hnsw'),EmbedderConfig(provider='hash_offline',dim=64))
        try:
            idx.add_many([(i,'s',f'document {i}') for i in range(100)])
            self.assertIsInstance(idx._faiss_index,faiss.IndexHNSWFlat)
            self.assertEqual(idx.search('document 81',1)[0].turn_id,81)
            idx.delete_turns([81]);idx.compact();self.assertNotIn(81,[r.turn_id for r in idx.search('document 81',5)])
        finally:idx.close()

    def test_cuda_expert_evictions(self):
        import torch
        from nexus_simple.runtimes.titan_120b import MoEExpertCache
        if not torch.cuda.is_available():self.skipTest('requires CUDA')
        cache=MoEExpertCache(device='cuda',max_vram_gb=.00014,max_ram_gb=.01,one_way_experts=True,prefetch_experts=True)
        torch.manual_seed(1);mods=[torch.nn.Linear(128,128).eval() for _ in range(4)];x=torch.randn(4,128)
        with torch.inference_mode():
            expected=torch.stack([m(x[i]) for i,m in enumerate(mods)])
            try:
                for i,m in enumerate(mods):cache.register_expert(0,i,m)
                xd=x.cuda();ids=torch.arange(4,device='cuda')[:,None];ws=torch.ones_like(ids,dtype=xd.dtype)
                for _ in range(2):torch.testing.assert_close(cache.forward_topk(0,xd,ids,ws).cpu(),expected,atol=3e-5,rtol=3e-4)
                self.assertGreater(cache.evictions,0)
            finally:cache.close()
            self.assertTrue(all(m.weight.device.type=='cpu' for m in mods))

    def test_hf_dynamic_cache_negative_crop_if_installed(self):
        try:
            import torch
            from transformers import LlamaConfig, LlamaForCausalLM
        except ImportError:
            self.skipTest('requires transformers')
        from nexus_simple import SpeculativeDecoder
        from nexus_simple.runtimes._round3_kv import HFCausalKV

        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        torch.manual_seed(4)
        cfg = LlamaConfig(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=128,
        )
        t_mod = LlamaForCausalLM(cfg).to(dev).eval()
        d_mod = LlamaForCausalLM(cfg).to(dev).eval()
        d_mod.load_state_dict(t_mod.state_dict())
        with torch.no_grad():
            d_mod.model.layers[-1].mlp.down_proj.weight.add_(0.25)

        prompt = torch.randint(1, 200, (1, 12), device=dev)
        dec = SpeculativeDecoder(lambda z: t_mod(z).logits, lambda z: d_mod(z).logits, gamma=3, temperature=0.0)
        with torch.inference_mode():
            out_kv = dec.generate_cached(prompt, target=HFCausalKV(t_mod), draft=HFCausalKV(d_mod), max_new_tokens=10)
            ref = prompt
            for _ in range(10):
                ref = torch.cat([ref, t_mod(ref).logits[:, -1, :].argmax(dim=-1, keepdim=True)], dim=-1)
        self.assertTrue(torch.equal(out_kv, ref))
