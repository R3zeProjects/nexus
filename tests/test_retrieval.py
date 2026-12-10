"""Numerical regression tests; deterministic reference ranking and BM25."""
import math
import random
import unittest
from collections import Counter, defaultdict

import numpy as np
from nexus_simple import EvidenceIndex, EmbedderConfig, VectorDBConfig, VectorMemoryIndex
from nexus_simple.evidence import tokens
from nexus_simple.vector_store import _top_indices


class RetrievalTests(unittest.TestCase):
    def test_topk_reference(self):
        rng = np.random.default_rng(42)
        for scores in (rng.normal(size=4096).astype('f'), rng.integers(0, 20, 4096).astype('f'),
                       np.zeros(4096, dtype='f'), np.r_[np.nan, np.inf, np.arange(4094, dtype='f')]):
            for k in (1, 5, 100, 1024, 4096, 0, -1):
                np.testing.assert_array_equal(_top_indices(scores, k), np.argsort(scores)[::-1][:k])

    def test_vector_matrix_after_incremental_ingest(self):
        def embed(texts):
            return [np.random.default_rng(int(t)).normal(size=32).tolist() for t in texts]
        idx = VectorMemoryIndex(VectorDBConfig(backend='memory'), EmbedderConfig(provider='callable', custom_fn=embed))
        for start, end in ((0, 1500), (1500, 1600)):
            idx.add_many([(i, str(i), str(i)) for i in range(start, end)])
            matrix = np.asarray(idx.embedder.embed([str(i) for i in range(end)]), dtype=np.float32)
            scores = matrix @ np.asarray(idx.embedder.embed(['5'])[0], dtype=np.float32)
            expected = np.argsort(scores)[::-1][:5]
            hits = idx.search('5', 5)
            self.assertEqual([h.turn_id for h in hits], expected.tolist())
            np.testing.assert_array_equal([h.score for h in hits], scores[expected])
        idx.close()

    def test_bm25_reference(self):
        rng = random.Random(42)
        idx = EvidenceIndex()
        for i in range(120):
            idx.add(str(i), 'reactor sensor ' + rng.choice(('green', 'red', 'blue')) + ' ' + str(i % 11))
        counts = [Counter(tokens(ev.text)) for ev in idx.docs]
        lengths = [sum(c.values()) for c in counts]
        for q in ('reactor green', 'sensor 3', '', 'missing'):
            scores = defaultdict(float)
            n = len(counts); avg = max(1., sum(lengths) / n)
            for term in set(tokens(q)):
                df = sum(term in c for c in counts)
                if not df:
                    continue
                idf = math.log(1 + (n-df+.5)/(df+.5))
                for i, c in enumerate(counts):
                    if term in c:
                        tf = c[term]
                        scores[i] += idf*tf*2.2/(tf+1.2*(.25+.75*lengths[i]/avg))
            expected = sorted(scores.items(), key=lambda z: (-z[1], z[0]))[:5]
            self.assertEqual([(h.source, h.score) for h in idx.search(q, 5)],
                             [(idx.docs[i].source, s) for i, s in expected])

    def test_faiss_if_available(self):
        try:
            import faiss  # noqa: F401
        except ImportError:
            self.skipTest('FAISS optional')
        cfg = EmbedderConfig(provider='hash_offline', dim=32)
        idx = VectorMemoryIndex(VectorDBConfig(backend='faiss'), cfg)
        idx.add_many([(1, 's', 'reactor alpha'), (2, 's', 'beta sensor')])
        self.assertEqual(idx.search('reactor alpha', 1)[0].turn_id, 1)
        idx.close()

    def test_http_embedder_validates_batch_indices_dim_and_finiteness(self):
        import io
        import json
        from unittest.mock import patch
        from nexus_simple.retrieval.embeddings import OpenAIHTTPEmbedder

        class _FakeResp:
            def __init__(self, payload):
                self._raw = json.dumps(payload).encode('utf-8')

            def read(self):
                return self._raw

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        emb = OpenAIHTTPEmbedder(EmbedderConfig(provider='openai_http', endpoint_url='http://localhost:9999/v1/embeddings', dim=2))

        with patch('urllib.request.urlopen', return_value=_FakeResp({
            'data': [
                {'index': 1, 'embedding': [0.0, 2.0]},
                {'index': 0, 'embedding': [3.0, 0.0]},
            ]
        })):
            vecs = emb.embed(['first', 'second'])
        self.assertAlmostEqual(vecs[0][0], 1.0, places=5)
        self.assertAlmostEqual(vecs[1][1], 1.0, places=5)

        bad_payloads = [
            {'data': [{'index': 0, 'embedding': [1.0, 0.0]}]},
            {'data': [{'index': 0, 'embedding': [1.0, 0.0]}, {'index': 0, 'embedding': [0.0, 1.0]}]},
            {'data': [{'index': 0, 'embedding': [1.0, 0.0]}, {'index': 2, 'embedding': [0.0, 1.0]}]},
            {'data': [{'index': 0, 'embedding': [1.0, 0.0]}, {'index': 1, 'embedding': [0.0, 1.0, 2.0]}]},
            {'data': [{'index': 0, 'embedding': [float('nan'), 0.0]}, {'index': 1, 'embedding': [0.0, 1.0]}]},
        ]
        for payload in bad_payloads:
            with patch('urllib.request.urlopen', return_value=_FakeResp(payload)):
                with self.assertRaises((ValueError, RuntimeError)):
                    emb.embed(['a', 'b'])

    def test_add_many_and_delete_turns_atomic_on_partial_batch_and_commit_error(self):
        import sqlite3
        import tempfile
        from pathlib import Path
        from nexus_simple.retrieval.embeddings import BaseEmbedder

        class _PartialSecondBatchEmbedder(BaseEmbedder):
            def __init__(self):
                self.fail_on_b = True

            def embed(self, texts):
                if self.fail_on_b and any(t.startswith('fail_b') for t in texts):
                    return [[1.0, 0.0, 0.0]]
                return [[1.0, float(i + 1), 0.0] for i, _ in enumerate(texts)]

        class _FailCommitConn:
            def __init__(self, real_conn):
                self._real = real_conn

            def __getattr__(self, name):
                return getattr(self._real, name)

            def commit(self):
                raise sqlite3.OperationalError('injected commit failure')

        with tempfile.TemporaryDirectory() as folder:
            db_path = str(Path(folder) / 'vec.db')
            emb = _PartialSecondBatchEmbedder()
            idx = VectorMemoryIndex(
                VectorDBConfig(backend='sqlite', db_path=db_path),
                EmbedderConfig(dim=3),
                embedder=emb,
            )
            real_conn = idx.conn
            try:
                idx.add_many([(1, 's', 'initial keep')])
                baseline_ids = [r.turn_id for r in idx.records()]
                self.assertEqual(baseline_ids, [1])

                with self.assertRaises(ValueError):
                    idx.add_many(
                        [(2, 's', 'good_a'), (3, 's', 'good_b'), (4, 's', 'fail_b1'), (5, 's', 'fail_b2')],
                        batch_size=2,
                    )
                self.assertEqual([r.turn_id for r in idx.records()], [1])
                self.assertEqual([h.turn_id for h in idx.search('initial keep', 5)], [1])

                idx.conn = _FailCommitConn(real_conn)
                with self.assertRaisesRegex(sqlite3.OperationalError, 'injected commit failure'):
                    idx.add_many([(2, 's', 'should_rollback')])
                self.assertEqual([r.turn_id for r in idx.records()], [1])
                self.assertEqual([h.turn_id for h in idx.search('initial keep', 5)], [1])

                with self.assertRaisesRegex(sqlite3.OperationalError, 'injected commit failure'):
                    idx.delete_turns([1])
                self.assertEqual([r.turn_id for r in idx.records()], [1])
                self.assertEqual([h.turn_id for h in idx.search('initial keep', 5)], [1])
            finally:
                idx.conn = real_conn
                idx.close()

            reopened = VectorMemoryIndex(
                VectorDBConfig(backend='sqlite', db_path=db_path),
                EmbedderConfig(dim=3),
                embedder=emb,
            )
            try:
                self.assertEqual([r.turn_id for r in reopened.records()], [1])
                self.assertEqual([h.turn_id for h in reopened.search('initial keep', 5)], [1])
            finally:
                reopened.close()

    def _make_unnormalized_embedder(self):
        from nexus_simple.retrieval.embeddings import BaseEmbedder

        fixed = {
            'alpha': [100.0, 0.0, 0.0],
            'beta': [0.6, 0.8, 0.0],
            'gamma': [3.0, 0.0, 4.0],
            'delta': [0.0, 10.0, 0.0],
            'query': [0.4, 2.0, 0.0],
        }

        class _FixedUnnormEmbedder(BaseEmbedder):
            def embed(self, texts):
                return [list(fixed[t]) for t in texts]

        return _FixedUnnormEmbedder()

    def test_memory_and_sqlite_parity_unnormalized_vectors_and_compact(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as folder:
            mem_idx = VectorMemoryIndex(
                VectorDBConfig(backend='memory', normalize_vectors=True),
                EmbedderConfig(dim=3),
                embedder=self._make_unnormalized_embedder(),
            )
            sql_idx = VectorMemoryIndex(
                VectorDBConfig(backend='sqlite', db_path=str(Path(folder) / 'p.db'), normalize_vectors=True),
                EmbedderConfig(dim=3),
                embedder=self._make_unnormalized_embedder(),
            )
            try:
                items = [(1, 's', 'alpha'), (2, 's', 'beta'), (3, 's', 'gamma'), (4, 's', 'delta')]
                mem_idx.add_many(items)
                sql_idx.add_many(items)
                mem_hits = mem_idx.search('query', 4)
                sql_hits = sql_idx.search('query', 4)
                self.assertEqual([h.turn_id for h in mem_hits], [4, 2, 1, 3])
                self.assertEqual([h.turn_id for h in sql_hits], [h.turn_id for h in mem_hits])
                for mh, sh in zip(mem_hits, sql_hits):
                    self.assertAlmostEqual(mh.score, sh.score, places=5)

                mem_idx.delete_turns([3])
                sql_idx.delete_turns([3])
                mem_idx.compact()
                sql_idx.compact()
                mem_after = mem_idx.search('query', 3)
                sql_after = sql_idx.search('query', 3)
                self.assertEqual([h.turn_id for h in mem_after], [4, 2, 1])
                self.assertEqual([h.turn_id for h in sql_after], [4, 2, 1])
                for mh, sh in zip(mem_after, sql_after):
                    self.assertAlmostEqual(mh.score, sh.score, places=5)
            finally:
                mem_idx.close()
                sql_idx.close()

    def test_faiss_parity_unnormalized_vectors_and_compact(self):
        try:
            import faiss  # noqa: F401
        except ImportError:
            self.skipTest('FAISS optional')

        mem_idx = VectorMemoryIndex(
            VectorDBConfig(backend='memory', normalize_vectors=True),
            EmbedderConfig(dim=3),
            embedder=self._make_unnormalized_embedder(),
        )
        faiss_idx = VectorMemoryIndex(
            VectorDBConfig(backend='faiss', normalize_vectors=True),
            EmbedderConfig(dim=3),
            embedder=self._make_unnormalized_embedder(),
        )
        try:
            items = [(1, 's', 'alpha'), (2, 's', 'beta'), (3, 's', 'gamma'), (4, 's', 'delta')]
            mem_idx.add_many(items)
            faiss_idx.add_many(items)
            mem_hits = mem_idx.search('query', 4)
            faiss_hits = faiss_idx.search('query', 4)
            self.assertEqual([h.turn_id for h in faiss_hits], [h.turn_id for h in mem_hits])
            for mh, fh in zip(mem_hits, faiss_hits):
                self.assertAlmostEqual(mh.score, fh.score, places=5)

            mem_idx.delete_turns([3])
            faiss_idx.delete_turns([3])
            mem_idx.compact()
            faiss_idx.compact()
            mem_after = mem_idx.search('query', 3)
            faiss_after = faiss_idx.search('query', 3)
            self.assertEqual([h.turn_id for h in faiss_after], [4, 2, 1])
            for mh, fh in zip(mem_after, faiss_after):
                self.assertAlmostEqual(mh.score, fh.score, places=5)
        finally:
            mem_idx.close()
            faiss_idx.close()

    def test_incremental_single_inserts_grow_capacity_without_copying_every_step(self):
        def embed(texts):
            return [np.random.default_rng(int(t)).normal(size=16).tolist() for t in texts]

        idx = VectorMemoryIndex(VectorDBConfig(backend='memory'), EmbedderConfig(provider='callable', custom_fn=embed))
        try:
            idx.add_many([(i, 's', str(i)) for i in range(120)])
            baseline = idx.search('7', 5)
            self.assertIsNotNone(idx._mat_buf)
            cap0 = idx._mat_buf.shape[0]
            self.assertEqual(cap0, 120)

            buf_ptrs = []
            for tid in range(120, 180):
                idx.add_many([(tid, 's', str(tid))])
                buf_ptrs.append(idx._mat_buf.ctypes.data)

            # 1.5x growth from 120 -> 180 reallocates at most once, not 60 times!
            self.assertLessEqual(len(set(buf_ptrs)), 2)
            self.assertEqual(idx._mat.shape, (180, 16))
            full_mat = np.asarray(idx.embedder.embed([str(i) for i in range(180)]), dtype=np.float32)
            np.testing.assert_allclose(idx._mat, full_mat, atol=1e-6)
            self.assertGreaterEqual(len(baseline), 5)

            idx.delete_turns([5, 10])
            self.assertEqual(idx.compact(), 2)
            self.assertEqual(idx._mat.shape, (178, 16))
        finally:
            idx.close()


if __name__ == '__main__':
    unittest.main()
