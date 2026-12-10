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

    def test_fact_revert_to_previous_value_on_off_on_and_reopen(self):
        with tempfile.TemporaryDirectory() as folder:
            with NexusMemory(
                save_dir=folder,
                embed_provider='hash_offline',
                use_bpcn=False,
                literal_fact_reply=True,
            ) as mem:
                self.assertEqual(mem.ingest('remember Reactor|status|ON'), 'written')
                self.assertEqual(mem.ingest('remember Reactor|status|OFF'), 'written')
                self.assertEqual(mem.ingest('remember Reactor|status|ON'), 'written')
                self.assertEqual(mem.ask('lookup Reactor|status')['answer'], 'ON')
                self.assertEqual(mem.ingest('remember Reactor|status|ON'), 'dedup_skipped')

                statuses = mem.ingest_many([
                    'remember Valve|state|OPEN',
                    'remember Valve|state|CLOSED',
                    'remember Valve|state|OPEN',
                ])
                self.assertEqual(statuses, ['written', 'written', 'written'])
                self.assertEqual(mem.ask('lookup Valve|state')['answer'], 'OPEN')

                self.assertNotEqual(mem.ingest('Diagnostic document chunk alpha-7'), 'dedup_skipped')
                self.assertEqual(mem.ingest('Diagnostic document chunk alpha-7'), 'dedup_skipped')
                self.assertEqual(mem.ingest('remember Reactor|status|OFF'), 'written')

            with NexusMemory(
                save_dir=folder,
                embed_provider='hash_offline',
                use_bpcn=False,
                literal_fact_reply=True,
            ) as mem:
                self.assertEqual(mem.ask('lookup Reactor|status')['answer'], 'OFF')
                self.assertEqual(mem.ingest('Diagnostic document chunk alpha-7'), 'dedup_skipped')
                self.assertEqual(mem.ingest('remember Reactor|status|ON'), 'written')
                self.assertEqual(mem.ask('lookup Reactor|status')['answer'], 'ON')

            with NexusMemory(
                save_dir=folder,
                embed_provider='hash_offline',
                use_bpcn=False,
                literal_fact_reply=True,
            ) as mem:
                self.assertEqual(mem.ask('lookup Reactor|status')['answer'], 'ON')

    def test_retry_after_transient_error_completes_without_extra_revision(self):
        import sqlite3

        with NexusMemory(embed_provider='hash_offline', use_bpcn=False, literal_fact_reply=True) as mem:
            orig_prepare = mem.ctrl.vec_db._prepare_add
            attempts = {'doc': 0, 'fact': 0}

            def flaky_doc_prepare(items):
                attempts['doc'] += 1
                if attempts['doc'] == 1:
                    raise RuntimeError('transient embedder error')
                return orig_prepare(items)

            with patch.object(mem.ctrl.vec_db, '_prepare_add', side_effect=flaky_doc_prepare):
                with self.assertRaisesRegex(RuntimeError, 'transient embedder error'):
                    mem.ingest('Transient doc chunk should not stay marked completed')
                self.assertEqual(mem.dedup_skipped, 0)
                status = mem.ingest('Transient doc chunk should not stay marked completed')
                self.assertNotEqual(status, 'dedup_skipped')
            self.assertEqual(mem.ingest('Transient doc chunk should not stay marked completed'), 'dedup_skipped')

            def flaky_fact_prepare(items):
                attempts['fact'] += 1
                if attempts['fact'] == 1:
                    raise RuntimeError('transient vector prepare failure')
                return orig_prepare(items)

            with patch.object(mem.ctrl.vec_db, '_prepare_add', side_effect=flaky_fact_prepare):
                with self.assertRaisesRegex(RuntimeError, 'transient vector prepare failure'):
                    mem.ingest('remember Pump|mode|AUTO')
                self.assertIsNone(mem.ctrl.svyaz.session._exact('Pump', 'mode'))
                self.assertEqual(mem.ingest('remember Pump|mode|AUTO'), 'written')
            fact = mem.ctrl.svyaz.session._exact('Pump', 'mode')
            self.assertIsNotNone(fact)
            self.assertEqual(fact.value, 'AUTO')
            rev_before_commit_fail = fact.revision

            orig_commit = mem.ctrl.vec_db._commit_prepared
            commit_calls = {'n': 0}

            def flaky_commit(prepared):
                commit_calls['n'] += 1
                if commit_calls['n'] == 1:
                    raise sqlite3.OperationalError('transient commit failure')
                return orig_commit(prepared)

            with patch.object(mem.ctrl.vec_db, '_commit_prepared', side_effect=flaky_commit):
                with self.assertRaisesRegex(sqlite3.OperationalError, 'transient commit failure'):
                    mem.ingest('remember Turbine|mode|BOOST')
                self.assertEqual(mem.ingest('remember Turbine|mode|BOOST'), 'written')
            turb = mem.ctrl.svyaz.session._exact('Turbine', 'mode')
            self.assertIsNotNone(turb)
            self.assertEqual(turb.value, 'BOOST')
            self.assertEqual(turb.revision, rev_before_commit_fail + 1)
            self.assertTrue(any(r.text == 'remember Turbine|mode|BOOST' for r in mem.ctrl.vec_db.records()))


if __name__ == '__main__':
    unittest.main()
