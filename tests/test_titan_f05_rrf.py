"""Fixed-rank S01. Test-only oracle uses the upstream snapshot; production code must not."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from fractions import Fraction
from itertools import chain, product
from pathlib import Path
import json
import math
import random
import unittest

from nexus_simple.retrieval.fusion import reciprocal_rank_fusion as legacy
from nexus_simple.retrieval.vector_store import VectorHit
from nexus_simple.retrieval.evidence import Evidence
from nexus_f05 import Fusion, Limits, merge_ids, CapacityError

FIX = Path(__file__).resolve().parent/"fixtures"/"titan_f05"
V = VectorHit(1, "turn_1", "same", .3)
E = Evidence("turn_1", 0, 4, "same", .2)
COMPAT = Fusion(binding="compat")
CANONICAL = Fusion(binding="canonical")


def materialize(row):
    vectors = [VectorHit(t, f"turn_{t}", f"v{i}", 0.1*i-1) for i,t in enumerate(row["vec"])]
    spans = [Evidence(name, 0, len(f"e{i}"), f"e{i}", 10.*i) for i,name in enumerate(row["lex"])]
    return vectors, spans


def lists(alphabet):
    return chain.from_iterable(product(alphabet, repeat=n) for n in range(5))


def oracle(v, e):
    """Derive each participant separately. Round each contribution and each addition."""
    timeline = v+e
    rows = []
    for t in set(timeline)-{None}:
        vi = tuple(i for i, x in enumerate(v) if x == t)
        ei = tuple(i for i, x in enumerate(e) if x == t)
        score = 0.
        for index in vi+ei:
            score = float(Fraction.from_float(score)+Fraction.from_float(float(Fraction(1, 60+index))))
        rows.append((t, score.hex(), vi, ei, timeline.index(t)))
    winners = sorted(rows, key=lambda x:(-float.fromhex(x[1]), x[-1]))[:max(4, len(v))]
    return sorted(winners)


def events(v, e):
    a = [VectorHit(t, f"turn_{t}", f"vector{i}", -float(i)) for i,t in enumerate(v)]
    b = [Evidence("missing" if t is None else f"turn_{t}", i, i+1, "x", float(i))
         for i,t in enumerate(e)]
    return a, b


class RankTests(unittest.TestCase):
    def test_r01_snapshot(self):
        rows = [json.loads(x) for x in (FIX/"inputs.jsonl").read_text(encoding="utf-8").splitlines()]
        expected = [json.loads(x) for x in (FIX/"expected.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 19)
        for row, check in zip(rows, expected, strict=True):
            self.assertEqual(row["id"], check["id"])
            hits = materialize(row)
            if row["want"] == "ValueError":
                with self.assertRaises(ValueError):
                    COMPAT(*hits)
                continue
            outcome = COMPAT(*hits)
            self.assertEqual(outcome, legacy(*hits))
            self.assertEqual([i for i, _ in outcome], row["want"])
            self.assertEqual(json.loads(json.dumps(outcome)), check["result"])

    def test_r02_tie_payload_and_scale(self):
        v, e = events((9,8,7,6,5), (4,3,2))
        self.assertEqual([i for i,_ in CANONICAL(v,e)], [3,4,7,8,9])
        self.assertEqual(CANONICAL(v,e), CANONICAL(
            [replace(h,score=100.-h.score) for h in v],
            [replace(h,score=-h.score) for h in e]))
        self.assertEqual(CANONICAL([V],[E,E]), [(1, ("turn_1","same"))])
        a = replace(E, text="word")
        b = replace(V, text="whole")
        self.assertEqual(COMPAT([V,b],[E,a]), [(1, ("turn_1","whole"))])
        self.assertEqual(COMPAT([],[a,E]), [(1, ("turn_1","word"))])
        self.assertEqual(CANONICAL([V,replace(V, turn_id=2,source="turn_2")],[]),
                         [(1, ("turn_1","same")),(2, ("turn_2","same"))])
        with self.assertRaises(ValueError):
            CANONICAL([V,b],[])
        self.assertEqual(merge_ids([1], [1,1]).rows[0].evidence_ranks, (0,1))
        self.assertEqual(merge_ids([1], []).rows[0].score, 1/60)
        self.assertTrue(merge_ids([9,8,7,6], [5]).truncated)
        self.assertFalse(merge_ids([], []).truncated)

    def test_r03_exhaustive_and_seeded(self):
        checked = 0
        for v in lists((1,2,3)):
            for e in lists((1,2,3,None)):
                result = merge_ids(v, e)
                actual = [(r.turn_id,r.score.hex(),r.vector_ranks,r.evidence_ranks,r.first)
                          for r in result.rows]
                self.assertEqual(actual, oracle(v,e))
                self.assertEqual(result.skipped, tuple(i for i,t in enumerate(e) if t is None))
                self.assertEqual(result.candidates, len(set(v+e)-{None}))
                self.assertEqual(result.limit, max(4,len(v)))
                vector, lexical = events(v,e)
                self.assertEqual(COMPAT(vector,lexical), legacy(vector,lexical))
                checked += 1
        self.assertEqual(checked, 41261)
        rng = random.Random(505010)
        for _ in range(2048):
            v = tuple(rng.randint(1,50) for _ in range(rng.randrange(65)))
            e = tuple(rng.randrange(51) or None for _ in range(rng.randrange(65)))
            hits = events(v,e)
            self.assertEqual(COMPAT(*hits), legacy(*hits))
        print(json.dumps({"compact_pairs":checked, "random_pairs":2048, "seed":505010}))

    def test_r04_suffix_and_binding(self):
        for label in ("doc_1", "turn_01", "turn_١", "turn_０４", "x__1", "_3", "turn_0",
                      "0", "7", "", "turn_", "turn_+2", "turn_-3", "turn_1 ", "turn_0x10"):
            item = replace(E, source=label)
            self.assertEqual(COMPAT([], [item]), legacy([], [item]))
            with self.assertRaises(ValueError):
                CANONICAL([], [item])
        for fn in (legacy, COMPAT, CANONICAL):
            with self.assertRaises(ValueError):
                fn([],[replace(E,source="turn_²")])
        with self.assertRaises(ValueError):
            CANONICAL([replace(V,source="turn_2")],[])
        self.assertEqual(COMPAT([replace(V,source="s")],[]), [(1, ("s","same"))])
        out = merge_ids([8,6,5,4], [None,1,2])
        self.assertEqual(out.skipped, (0,))
        self.assertEqual(out.rows[0].evidence_ranks, (1,))
        self.assertEqual(out.rows[0].score, 1/61)

    def test_r05_types_limits_and_failures(self):
        for bad in (-1, 0, False, True, 1.0, Fraction(1,3), "0x10", "1", "a", "🌿", None, 2**63):
            with self.assertRaises((ValueError,TypeError)):
                merge_ids((bad,), ())
            with self.assertRaises((ValueError,TypeError)):
                COMPAT([replace(V, turn_id=bad)], [])
        for bad in (math.inf, -math.inf, math.nan, True, None, "1.", 10**400):
            with self.assertRaises((ValueError,TypeError)):
                COMPAT([replace(V,score=bad)], [])
            with self.assertRaises((ValueError,TypeError)):
                COMPAT([], [replace(E,score=bad)])
        for score in (-1., 0, 1.6e308, 5e-324):
            self.assertEqual(COMPAT([replace(V,score=score)],[]), [(1,("turn_1","same"))])
        for bad in (dict(start=-1), dict(start=True), dict(end=3), dict(end=2**63),
                    dict(start=4,end=1), dict(text=None), dict(source=5)):
            with self.assertRaises((ValueError,TypeError)):
                COMPAT([], [replace(E, **bad)])
        for x in (object(), (1,2), {"turn_id":1}):
            with self.assertRaises(TypeError):
                COMPAT([x], [])
        for x in ("invalid", None, 5):
            with self.assertRaises((ValueError,TypeError)):
                Fusion(binding=x)
        self.assertEqual(merge_ids([2**63-1],[]).rows[0].turn_id, 2**63-1)
        with self.assertRaises(ValueError):
            COMPAT([], [replace(E, source="turn_9223372036854775808")])

    def test_r06_capacity_no_partial_or_shared_state(self):
        # 6 bytes of source and 6 of payload in 2 codepoints.
        e = replace(E,text="🌿я",end=2)
        hit = Fusion(binding="canonical", limits=Limits(1,12))
        self.assertEqual(hit([], [e]), [(1, ("turn_1","🌿я"))])
        with self.assertRaises(CapacityError):
            Fusion(binding="canonical", limits=Limits(1,11))([], [e])
        with self.assertRaises(CapacityError):
            hit([V], [e])
        with self.assertRaises(CapacityError):
            merge_ids([], [1, None], limits=Limits(1,12))
        for value in (0,-1,False,1.2,2**63):
            with self.assertRaises((TypeError, ValueError)):
                Limits(value, 16)
        with self.assertRaises(TypeError):
            COMPAT((x for x in (V,)),[])
        class WrongLength(list):
            def __len__(self): return 2
        with self.assertRaises(ValueError):
            COMPAT(WrongLength([V]), [])
        class Broken(list):
            def __getitem__(self, i):
                raise OSError("controlled input failure")
        with self.assertRaises(OSError):
            COMPAT(Broken([V]),[])
        v, e = events((2,3,4), (5,8,9))
        before = (v.copy(),e.copy())
        answer = CANONICAL(v,e)
        answer.clear()
        self.assertEqual(CANONICAL(v,e), legacy(v,e))
        self.assertEqual((v,e), before)
        with ThreadPoolExecutor(4) as pool:
            outcomes = list(pool.map(lambda i: CANONICAL([v[i%3]],e), range(240)))
        for i,seen in enumerate(outcomes):
            self.assertEqual(seen, legacy([v[i%3]],e))

    def test_r07_large(self):
        n = 100000
        vector, lexical = events(tuple(range(1,n+1)), tuple(range(2*n, n, -1)))
        expected = legacy(vector, lexical)
        actual = CANONICAL(vector, lexical)
        self.assertEqual(actual, expected)
        self.assertEqual(len(actual), n)
        self.assertEqual(actual[0][0], 1)
        self.assertEqual(actual[-1][0], 2*n)
        print(json.dumps({"input_occurrences":2*n, "output_turns":n}))


class Reported(list):
    def __init__(self, value, n):
        super().__init__(value)
        self.n = n

    def __len__(self):
        return self.n


class Bounds(unittest.TestCase):
    def test_r06a_inconsistent_count(self):
        for size in (0,1,3):
            with self.assertRaises(ValueError):
                merge_ids(Reported([4,8],size), ())
        class SourceFault(Reported):
            def __getitem__(self, i):
                if i == self.n:
                    raise OSError("test boundary failure")
                return super().__getitem__(i)
        with self.assertRaises(OSError):
            merge_ids([], SourceFault([4,8],2))
        self.assertEqual([x.turn_id for x in merge_ids(Reported([4,8],2), ()).rows], [4,8])


if __name__ == "__main__":
    unittest.main()
