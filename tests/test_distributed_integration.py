"""Nexus facade, local/remote parity, replaceable expert and network contracts."""
import json
from pathlib import Path
from contextlib import closing
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np

from nexus_simple import (NexusEngine, NexusConfig, RetrievalSettings, BPCNSettings,
                          DistributedConfig, NetworkSettings, NodeConfig, ComponentFactories)
from nexus_simple.distributed.expert import Expert
from nexus_simple.distributed.node import Node
from nexus_simple.distributed.router import Router, Endpoint
from nexus_simple.distributed.policies import NetworkPolicies
from nexus_simple.distributed.runtime import create_node, build_predictor, LocalExpertPredictor
from nexus_simple.distributed.optimization import AdaptiveBatch

KEY = b'fixture-key-only-for-tests-0123456789'


def model(seed):
    rng = np.random.default_rng(seed)
    return Expert([rng.normal(size=(12, 16)), np.zeros(16), rng.normal(size=16), np.zeros(1)])


class DistributedIntegrationTests(unittest.TestCase):
    def test_local_remote_facade_parity_and_stats(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            models = {i: model(i) for i in range(2)}
            paths = {i: str(root/f'{i}.npz') for i in models}
            for i, e in models.items():
                e.save(paths[i])
            network = NetworkSettings(workers=2, max_rows=31)
            node = create_node(NodeConfig(paths, port=0, network=network), key=KEY)
            thread = threading.Thread(target=node.serve_forever, kwargs={'poll_interval': .01}, daemon=True)
            thread.start()
            try:
                routes = root/'routes.json'
                routes.write_text(json.dumps({'dim': 12, 'routes': {str(i): [{'host': node.server_address[0],
                    'port': node.server_address[1], 'version': e.version.hex(), 'max_rows': node.rows[i]}]
                    for i, e in models.items()}}), encoding='utf-8')
                common = dict(retrieval=RetrievalSettings(embed_provider='hash_offline'), bpcn=BPCNSettings(use_bpcn=False))
                x = np.random.default_rng(42).normal(size=(513, 12)).astype('f')
                t = np.arange(len(x)) % 2
                local = NexusConfig(**common, distributed=DistributedConfig(mode='local', models=paths, network=network))
                remote = NexusConfig(**common, distributed=DistributedConfig(mode='remote', routes_file=routes, network=network))
                with NexusEngine(config=local) as a, NexusEngine(config=remote, components=ComponentFactories(
                    expert_predictor=lambda cfg: build_predictor(cfg, key=KEY))) as b:
                    self.assertFalse(a.expert_stats()['initialized'])
                    self.assertFalse(b.expert_stats()['initialized'])
                    z = a.predict_experts(x, t)
                    q = b.predict_experts(x, t)
                    np.testing.assert_allclose(z, q, rtol=1e-5, atol=1e-5)
                    np.testing.assert_array_equal(z > 0, q > 0)
                    self.assertEqual(a.expert_stats()['sent_bytes'], 0)
                    self.assertGreater(b.expert_stats()['sent_bytes'], 0)
                    self.assertEqual(b.expert_stats()['endpoints'], 1)
                    self.assertEqual(a.memory.stats()['turns_indexed'], 0)
            finally:
                node.shutdown(); node.server_close(); thread.join(2)

    def test_replace_expert_without_dense_weight_fields(self):
        class Kernel:
            dim = 12
            version = bytes(32)
            weight_bytes = 12
            activation_bytes_per_row = 64
            def logits(self, x): return x.sum(axis=1)
        kernel = Kernel()
        with closing(LocalExpertPredictor({0: kernel})) as local:
            x = np.ones((5, 12), dtype='f')
            np.testing.assert_array_equal(local.predict(x, np.zeros(5, dtype=int)), np.full(5, 12))
        with Node(('127.0.0.1', 0), {0: kernel}, KEY, max_rows=3) as node:
            self.assertEqual(node.rows[0], 3)
            thread = threading.Thread(target=node.serve_forever, kwargs={'poll_interval': .01}, daemon=True)
            thread.start()
            try:
                with Router({0: [Endpoint(*node.server_address, kernel.version, 3)]}, KEY, dim=12) as router:
                    np.testing.assert_array_equal(router.predict(x, np.zeros(5, dtype=int)), np.full(5, 12))
            finally:
                node.shutdown(); thread.join(2)

    def test_custom_batch_policy_and_invalid_limit(self):
        calls = []
        class Batch(AdaptiveBatch):
            def rows(self, n): calls.append(n); return 1
        m = model(3)
        with Node(('127.0.0.1', 0), {0: m}, KEY) as node:
            thread = threading.Thread(target=node.serve_forever, kwargs={'poll_interval': .01}, daemon=True)
            thread.start()
            try:
                endpoint = Endpoint(*node.server_address, m.version, 4)
                with Router({0: [endpoint]}, KEY, dim=12, policies=NetworkPolicies(batch=Batch)) as router:
                    x = np.ones((5,12), dtype='f')
                    t = np.zeros(5, dtype=int)
                    np.testing.assert_allclose(router.predict(x,t), m.logits(x), rtol=1e-5, atol=1e-5)
                    self.assertEqual(len(calls), 5)
                    router.batches[0].rows = lambda n: 0
                    with self.assertRaisesRegex(ValueError, 'batch policy'):
                        router.predict(x,t)
            finally:
                node.shutdown(); thread.join(2)

    def test_settings_validation(self):
        for kwargs in ({'mode':'remote'}, {'mode':'local'}, {'mode':'disabled','models':{0:'a'}},
                       {'mode':'local','models':{0:'a','0':'b'}}):
            with self.assertRaises(ValueError): DistributedConfig(**kwargs)
        with self.assertRaises(ValueError): NetworkSettings(upload_mbps=.001)
        with self.assertRaises(ValueError): NodeConfig({0:'x'}, cert_file='cert')


if __name__ == '__main__': unittest.main()
