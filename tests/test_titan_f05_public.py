"""Public v0.7.4 hooks on synthetic text, real old BM25/hash_offline, no external model."""
from dataclasses import asdict
import json
import unittest
from unittest.mock import patch

from nexus_simple import ComponentFactories, NexusEngine, NexusMemory
from nexus_simple.retrieval.fusion import reciprocal_rank_fusion as legacy
from nexus_f05 import Fusion


DOCS = [f"Spec item {i}: VSCode-UI parameter_{i} is value_{i}." for i in range(1,8)]
DOCS += ["Lamp | color = amber",
         "Калибровка модуля Омега завершена. Модуль Омега отключён.",
         "Module Mercury: one setting. Another setting for Mercury.",
         "Северное окно открыто. Показание датчика 12."]
QUERIES = [("VSCode-UI parameter", 7, 0.), ("lookup Lamp | color", 5, 0.),
           ("Модуль Омега", 3, 0.), ("Mercury setting", 5, 1.),
           ("Северное окно", 1, .2), ("", 3, 1.)]


class Recorder:
    def __init__(self, func):
        self.func = func
        self.entries = []

    def __call__(self, vector, evidence):
        result = self.func(vector, evidence)
        self.entries.append({"vectors":len(vector), "evidence":len(evidence),
                             "order":[i for i, _ in result]})
        return result


def query(memory, recorder):
    memory.ingest_many(DOCS)
    rows = []
    for q,k,s in QUERIES:
        ctx = memory.ask_context(q, top_k=k, min_score=s, max_chars=4000)
        rows.append(asdict(ctx))
    result = memory.ask_context_dynamic("lookup Lamp | color")
    dynamic = {**result, "context":asdict(result["context"])}
    return rows, dynamic, recorder.entries


def run(host, fusion, *, vectors):
    rec = Recorder(fusion)
    settings = dict(components=ComponentFactories(fusion=rec), use_vector_db=vectors,
                    embed_provider="hash_offline", use_bpcn=False, enable_answer_cache=False)
    with host(**settings) as obj:
        memory = obj if host is NexusMemory else obj.memory
        return query(memory, rec)


class Public(unittest.TestCase):
    def test_p01_two_hosts_both_channels(self):
        for host in (NexusMemory, NexusEngine):
            for vectors in (True, False):
                expected = run(host, legacy, vectors=vectors)
                with patch("nexus_simple.retrieval.fusion.reciprocal_rank_fusion", side_effect=AssertionError):
                    for mode in ("compat", "canonical"):
                        got = run(host, Fusion(binding=mode), vectors=vectors)
                        self.assertEqual(expected, got)
                again = run(host, legacy, vectors=vectors)
                self.assertEqual(expected, again)
                contexts, dynamic, calls = got
                self.assertGreaterEqual(len(calls), len(QUERIES)+1)
                self.assertEqual((dynamic["context"]["retrieved_value"], dynamic["context"]["revision"]),
                                 ("amber", contexts[1]["revision"]))
                self.assertEqual(contexts[1]["retrieved_value"], "amber")
                self.assertTrue(any(x["evidence"] for x in calls))
                self.assertEqual(any(x["vectors"] for x in calls), vectors)
                if vectors:
                    self.assertTrue(any(x["vectors"] and x["evidence"] for x in calls))
                    self.assertGreater(len(calls[0]["order"]),4)
                print(json.dumps({"host":host.__name__, "vector":vectors, "calls":calls}))


if __name__ == "__main__":
    unittest.main()
