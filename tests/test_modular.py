"""Dependency-injection and compatibility contracts, runnable without NumPy."""
import importlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace

from nexus_simple import (NexusEngine, NexusMemory, NexusConfig, ComponentFactories, StorageSettings,
                          RetrievalSettings, BPCNSettings, ContextSettings, RetrievalBudget,
                          VectorRecord, VectorHit, LocalLLMReply, FactStore)
from nexus_simple.context.chunking import chunk_text
from nexus_simple.runtimes.generation import GenerationAdapter


class RecordingIndex:
    """Independent fake implementation: no _items, _qcache, or db_cfg."""
    def __init__(self):
        self.data = []
        self.closed = 0
        self.queries = []

    def add_many(self, items, batch_size=32):
        self.data.extend(VectorRecord(*item) for item in items)

    def records(self):
        return iter(self.data)

    def record_count(self):
        return len(self.data)

    def query_cache_size(self):
        return 0

    def search(self, query, top_k=None):
        self.queries.append((query, top_k))
        return [VectorHit(r.turn_id, r.source, r.text, .9) for r in self.data[:top_k]]

    def close(self):
        self.closed += 1


class FakeText:
    def __init__(self, cfg):
        self.cfg = cfg
        self.closed = 0

    def chat(self, system_prompt, user_prompt, **options):
        return LocalLLMReply('TEXT', 12, 1, .1)

    def __call__(self, system_prompt, user_prompt):
        return self.chat(system_prompt, user_prompt).text

    def close(self):
        self.closed += 1


class ConstantGeneration(GenerationAdapter):
    def __init__(self):
        self.closed = 0

    def ask(self, memory, question, **options):
        return {'answer': 'CUSTOM', 'question': question}

    def close(self):
        self.closed += 1


class ModularTests(unittest.TestCase):
    def config(self, **kw):
        return replace(NexusConfig(retrieval=RetrievalSettings(embed_provider='hash_offline'),
                                   bpcn=BPCNSettings(use_bpcn=False)), **kw)

    def test_legacy_modules_are_identical(self):
        from nexus_simple import vector_store, evidence, store, local_llm
        for legacy, name in [(vector_store, 'retrieval.vector_store'), (evidence, 'retrieval.evidence'),
                             (store, 'memory_core.store'), (local_llm, 'runtimes.local_llm')]:
            self.assertIs(legacy, importlib.import_module('nexus_simple.' + name))

    def test_settings_json_and_unknown_keys(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'settings.json'
            path.write_text(json.dumps({'retrieval': {'embed_provider': 'hash_offline', 'embed_dim': 24},
                                        'bpcn': {'use_bpcn': False}}), encoding='utf-8')
            cfg = NexusConfig.from_json(path)
            self.assertEqual(cfg.retrieval.embed_dim, 24)
            with NexusEngine(config=cfg) as engine:
                self.assertEqual(engine.memory.ctrl.config.embedder.dim, 24)
            with self.assertRaises(ValueError):
                NexusConfig.from_mapping({'typo': {}})
            with self.assertRaises(ValueError):
                NexusEngine(config=cfg, use_bpcn=False)

    def test_components_independent_and_no_private_index_access(self):
        indexes, texts, embedded, chunks, fusion_calls = [], [], [], [], []
        def make_index(*args):
            obj = RecordingIndex(); indexes.append(obj); return obj
        def make_text(cfg):
            obj = FakeText(cfg); texts.append(obj); return obj
        def make_embed(cfg):
            embedded.append(cfg.dim)
            return object()  # This vector implementation does not require an embedder.
        def chunker(text, max_chars, overlap):
            chunks.append(text)
            return chunk_text(text, max_chars, overlap)
        def fusion(v, e):
            fusion_calls.append((len(v), len(e)))
            return [(h.turn_id, (h.source, h.text)) for h in v]
        components = ComponentFactories(vector_index=make_index, text_client=make_text, embedder=make_embed,
                                       chunker=chunker, fusion=fusion,
                                       context_budget=lambda *a, **k: RetrievalBudget(1, .5, 200))
        with NexusEngine(config=self.config(), components=components) as a, NexusEngine(config=self.config(), components=components) as b:
            a.memory.ingest('Unit A is active.')
            self.assertEqual(a.memory.stats()['vector_items'], 1)
            self.assertEqual(b.memory.stats()['vector_items'], 0)
            self.assertEqual(a.ask('Unit A?')['answer'], 'TEXT')
            self.assertEqual(indexes[0].queries[-1][1], 1)
            self.assertEqual(len(chunks), 1)
            self.assertTrue(fusion_calls)
            self.assertEqual(embedded, [384, 384])
        self.assertEqual([x.closed for x in indexes], [1, 1])
        self.assertEqual([x.closed for x in texts], [1, 1])

    def test_dynamic_settings_do_not_mutate_storage(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = self.config(storage=StorageSettings(save_dir=d), retrieval=RetrievalSettings(
                embed_provider='hash_offline', vector_sqlite_compression=True, top_k=9))
            with NexusMemory.from_config(cfg) as mem:
                original = mem.ctrl.config
                mem.ingest('Unit A is active.')
                mem.ask_context_dynamic('What is Unit A status?')
                self.assertIs(mem.ctrl.config, original)
                self.assertTrue(mem.ctrl.vec_db.db_cfg.sqlite_compression)
                self.assertEqual(mem.ctrl.vec_db.db_cfg.top_k, 9)
                mem.reset()
                self.assertEqual(mem.stats()['vector_items'], 1)
                self.assertEqual(mem.stats()['turns_indexed'], 1)
                self.assertEqual(mem.ingest('Unit A is active.'), 'dedup_skipped')
                mem.ingest('Unit B is active.')
                self.assertEqual(mem.stats()['turns_indexed'], 2)
            with NexusMemory.from_config(cfg) as mem:
                self.assertEqual(mem.stats()['turns_indexed'], 2)

    def test_custom_generation_and_close(self):
        backend = ConstantGeneration()
        engine = NexusEngine(config=self.config(), generation_backends={'custom': backend})
        self.assertIn('custom', engine.generation_backends)
        self.assertEqual(engine.ask('x', model='custom')['answer'], 'CUSTOM')
        engine.chat('hello', model='custom', remember_turn=False, remember_reply=False)
        self.assertEqual(engine.memory.stats()['turns_indexed'], 0)
        engine.close(); engine.close()
        self.assertEqual(backend.closed, 1)
        with self.assertRaises(RuntimeError):
            engine.ask('x', model='custom')

    def test_failed_construction_closes_owned_resources(self):
        stores, clients = [], []
        def make_fact(path, **kw):
            store = FactStore(path, **kw); stores.append(store); return store
        def make_text(cfg):
            client = FakeText(cfg); clients.append(client); return client
        def fail(*a):
            raise RuntimeError('fixture failure')
        components = ComponentFactories(fact_store=make_fact, text_client=make_text, vector_index=fail)
        with self.assertRaisesRegex(RuntimeError, 'fixture failure'):
            NexusEngine(config=self.config(), components=components)
        self.assertTrue(stores[0]._closed)
        self.assertEqual(clients[0].closed, 1)

    def test_replace_long_context_algorithm(self):
        class CustomLongQuery:
            def map_reduce_query(self, text, call, **kw):
                return {'answer': call('map', text), 'strategy': 'custom_map'}
            def process_giant_query(self, text, call, **kw):
                return {'answer': call('prefilter', text), 'strategy': 'custom_filter'}
        with NexusMemory.from_config(self.config(), components=ComponentFactories(
                long_query=lambda context, chunker: CustomLongQuery())) as mem:
            call = lambda system, text: system + ':' + text
            self.assertEqual(mem.map_reduce_query('x', call)['answer'], 'map:x')
            self.assertEqual(mem.process_giant_query('x', call)['strategy'], 'custom_filter')

    def test_no_optional_dependency_import_in_stdlib(self):
        result = subprocess.run([sys.executable, '-S', '-c',
            "import sys; import nexus_simple; from nexus_simple import NexusConfig; "
            "assert 'numpy' not in sys.modules and 'torch' not in sys.modules; "
            "assert NexusConfig().distributed.mode == 'disabled'"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_disabled_vector_and_budget(self):
        def fail(*a, **kw):
            raise AssertionError('disabled backend initialized')
        cfg = self.config(retrieval=RetrievalSettings(enabled=False), context=ContextSettings(literal_fact_reply=True))
        with NexusEngine(config=cfg, components=ComponentFactories(embedder=fail, vector_index=fail, budget=fail)) as engine:
            engine.memory.ingest('Unit A is active.')
            self.assertEqual(engine.memory.stats()['vector_items'], 0)
            self.assertFalse(engine.expert_stats()['initialized'])
            with self.assertRaises(RuntimeError):
                engine.predict_experts([], [])

    def test_lazy_numeric_factory_and_ownership(self):
        calls = []
        class Predictor:
            def predict(self, features, tasks): return list(tasks)
            def stats(self): return {'mode': 'custom'}
            def close(self): calls.append('closed')
        cfg = NexusConfig.from_mapping({'bpcn': {'use_bpcn': False}, 'retrieval': {'embed_provider': 'hash_offline'},
                                        'distributed': {'mode': 'local', 'models': {'0': 'unused.npz'}}})
        def factory(config):
            calls.append(config.mode); return Predictor()
        with NexusEngine(config=cfg, components=ComponentFactories(expert_predictor=factory)) as engine:
            self.assertEqual(calls, [])
            self.assertEqual(engine.predict_experts([], [3, 5]), [3, 5])
            self.assertTrue(engine.expert_stats()['initialized'])
            self.assertEqual(engine.predict_experts([], [8]), [8])
            self.assertEqual(calls, ['local'])
        self.assertEqual(calls, ['local', 'closed'])


if __name__ == '__main__':
    unittest.main()
