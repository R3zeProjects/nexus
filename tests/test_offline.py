"""Standard-library contract tests; run with or without optional numerical packages."""
import tempfile
import unittest
from lexical_fixtures import LEXICAL_FIXTURES
from pathlib import Path
from unittest.mock import patch

from nexus_simple import ACSOEClient, EmbedderConfig, NexusMemory, VectorDBConfig, VectorMemoryIndex, chunk_text
from nexus_simple.local_llm import LocalLLMClient, LocalLLMReply


class OfflineTests(unittest.TestCase):
    def test_chunks_are_bounded(self):
        for text in ('', 'hello', 'Short. ' + 'x' * 1000, LEXICAL_FIXTURES['test_offline_1'] + LEXICAL_FIXTURES['test_offline_3'] * 700):
            parts = chunk_text(text, max_chars=64, overlap=8)
            self.assertTrue(all(0 < len(part) <= 64 for part in parts))
            if text:
                self.assertTrue(parts)
                self.assertEqual(parts[-1][-1], text[-1])
        for size, overlap in ((0, 0), (5, 5), (5, -1)):
            with self.assertRaises(ValueError):
                chunk_text('text', size, overlap)

    def test_map_reduce_respects_budget(self):
        with NexusMemory(embed_provider='hash_offline', use_bpcn=False) as mem:
            calls = []
            def callback(system, user):
                calls.append(len(user))
                return 'summary'
            result = mem.map_reduce_query('Record alpha. ' * 500, callback,
                                          max_prompt_chars=2000, overlap=50)
            self.assertGreater(result['chunks'], 1)
            self.assertEqual(result['answer'], 'summary')
            self.assertTrue(all(n <= 2000 for n in calls))

    def test_map_reduce_nonconvergent(self):
        with NexusMemory(embed_provider='hash_offline', use_bpcn=False) as mem:
            with self.assertRaisesRegex(RuntimeError, 'did not reduce'):
                mem.map_reduce_query('Record alpha. ' * 500,
                                     lambda s, p: 'x' * 1100,
                                     max_prompt_chars=2000, overlap=50)
            with self.assertRaises(ValueError):
                mem.map_reduce_query('Record alpha. ' * 500, lambda s, p: 'x' * 3000,
                                     max_prompt_chars=2000, overlap=50)

    def test_vector_empty_unicode_reopen(self):
        with tempfile.TemporaryDirectory() as folder:
            cfg = VectorDBConfig(backend='sqlite', db_path=str(Path(folder) / 'v.db'))
            embed = EmbedderConfig(provider='hash_offline', dim=24)
            idx = VectorMemoryIndex(cfg, embed)
            self.assertEqual(idx.search('test'), [])
            idx.add_many([(1, 'source', 'alpha'), (2, 'source', LEXICAL_FIXTURES['test_offline_5']), (3, 'source', 'beta')])
            expected = idx.search(LEXICAL_FIXTURES['test_offline_2'], 3)
            idx.close()
            idx = VectorMemoryIndex(cfg, embed)
            try:
                actual = idx.search(LEXICAL_FIXTURES['test_offline_4'], 3)
                self.assertEqual([x.turn_id for x in actual], [x.turn_id for x in expected])
                for a, b in zip(actual, expected):
                    self.assertAlmostEqual(a.score, b.score, places=6)
            finally:
                idx.close()

    def test_literal_fact(self):
        with NexusMemory(embed_provider='hash_offline', use_bpcn=False,
                         literal_fact_reply=True) as mem:
            self.assertEqual(mem.ingest('remember Reactor A|status|GREEN'), 'written')
            with patch.object(LocalLLMClient, 'chat', return_value=LocalLLMReply('fixture', 5, 1, 1)) as call:
                self.assertEqual(mem.ask('lookup Reactor A|status')['answer'], 'GREEN')
                call.assert_not_called()
                self.assertEqual(mem.ask('lookup Missing|status')['answer'], 'fixture')
                call.assert_called_once()

    def test_latest_checkpoint_opt_in(self):
        fixture = '''import sys
from pathlib import Path
args = sys.argv[1:]
work = Path(args[args.index('--work')+1]); work.mkdir()
checkpoint = Path(args[args.index('--checkpoint')+1]); checkpoint.mkdir()
if '--restore' in args: assert Path(args[args.index('--restore')+1]).is_dir()
print('generated_pieces=ok')
print('tokens=3 layers=2 vocab=10 trained_context=32 kv_bytes=64 kv_read_bytes=0 kv_write_bytes=64 cache_hits=0 cache_misses=2 peak_page_bytes=32')
'''
        for retain in (True, False):
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                model = root / 'model.gguf'; model.write_bytes(b'mock')
                exe = root / 'native.py'; exe.write_text(fixture, encoding='utf-8')
                client = ACSOEClient(model, work_dir=root / 'sessions', executable=exe, retain_latest=retain)
                first = client.generate('first')
                second = client.generate('second')
                self.assertEqual(first['text'], second['text'])
                self.assertTrue(Path(second['checkpoint']).is_dir())
                self.assertEqual(Path(first['checkpoint']).exists(), not retain)
                self.assertEqual(len(list(client.work_dir.iterdir())), 1 if retain else 4)

    def test_prefilter_respects_max_prompt_chars(self):
        with NexusMemory(embed_provider='hash_offline', use_bpcn=False) as mem:
            prompts = []
            text = ('Diagnostic routine nominal. ' * 2500) + 'Target value of Sensor X is 42.\nQuestion: Sensor X?'
            res = mem.process_giant_query(
                text,
                lambda _s, u: (prompts.append(len(u)), '42')[1],
                max_prompt_chars=2500,
                pre_filter_top_k=5,
                mode='prefilter',
            )
            self.assertEqual(res['strategy'], 'hierarchical_prefilter_with_memory')
            self.assertTrue(all(n <= 2500 for n in prompts))


if __name__ == '__main__':
    unittest.main()
