"""Local and network execution share an explicit numeric inference contract."""
from __future__ import annotations
import json
from pathlib import Path
import ssl
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .config import DistributedConfig, NodeConfig
from .expert import Expert
from .node import Node
from .router import Router, Endpoint
from .transport import key_from_env


def load_routes(path):
    config = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(config, dict) or type(config.get('dim')) is not int or config['dim'] < 1:
        raise ValueError('invalid route dimensions')
    routes = {}
    for key, entries in config['routes'].items():
        if not key.isdecimal() or int(key) in routes or not isinstance(entries, list):
            raise ValueError('invalid or duplicate route ID')
        routes[int(key)] = [Endpoint(e['host'], e['port'], bytes.fromhex(e['version']), e.get('max_rows', 4096))
                            for e in entries]
    return config['dim'], routes


def load_models(paths, loader=Expert.load, max_weight_bytes=None):
    # Models and archive paths are trusted inputs, as in the upstream runtime.
    result = {}
    total = 0
    for i, path in paths.items():
        expert = loader(path)
        total += expert.weight_bytes
        if max_weight_bytes is not None and total > max_weight_bytes:
            raise ValueError('weight budget exceeded')
        result[i] = expert
    return result


def create_node(config: NodeConfig, *, loader=Expert.load, policies=None, key=None):
    """Return a configured server; the caller explicitly starts/stops it."""
    tls = None
    if config.cert_file is not None:
        tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls.minimum_version = ssl.TLSVersion.TLSv1_2
        tls.load_cert_chain(config.cert_file, config.private_key_file)
    return Node((config.host, config.port), load_models(config.models, loader, config.max_weight_bytes),
                key_from_env(config.auth_env) if key is None else key, tls=tls, policies=policies,
                max_weight_bytes=config.max_weight_bytes, max_activation_bytes=config.max_activation_bytes,
                **config.network.kwargs())


class LocalExpertPredictor:
    """Execute independent experts locally; batch and activation limits remain explicit."""
    def __init__(self, experts, *, workers=4, max_rows=4096,
                 max_weight_bytes=256*1024**2, max_activation_bytes=64*1024**2):
        if (not experts or min(workers, max_rows, max_weight_bytes, max_activation_bytes) < 1
                or len({e.dim for e in experts.values()}) != 1
                or any(type(i) is not int or not 0 <= i < 2**32 for i in experts)):
            raise ValueError('invalid local expert configuration')
        self.experts = dict(experts)
        if any(e.dim < 1 or e.activation_bytes_per_row < 1 or e.weight_bytes < 0 or len(e.version) != 32
               for e in self.experts.values()):
            raise ValueError('invalid expert contract')
        self.dim = next(iter(experts.values())).dim
        self.workers = workers
        self.weight_bytes = sum(e.weight_bytes for e in experts.values())
        if self.weight_bytes > max_weight_bytes:
            raise ValueError('weight budget exceeded')
        self.rows = {i: min(max_rows, max_activation_bytes // (workers * e.activation_bytes_per_row))
                     for i, e in experts.items()}
        if min(self.rows.values()) < 1:
            raise ValueError('activation budget too small')
        self.lock = threading.Lock()
        self.closed = False
        self.predicted_rows = 0

    def predict(self, features, tasks):
        with self.lock:
            if self.closed:
                raise RuntimeError('predictor is closed')
            x, tasks = np.asarray(features, dtype='<f4'), np.asarray(tasks)
            if (x.ndim != 2 or x.shape[1] != self.dim or tasks.shape != (len(x),)
                    or tasks.dtype.kind not in 'iu' or not np.isfinite(x).all()
                    or not set(map(int, np.unique(tasks))) <= self.experts.keys()):
                raise ValueError('invalid input or task IDs')
            output = np.empty(len(x), dtype='<f4')

            def run(i):
                indices = np.flatnonzero(tasks == i)
                for start in range(0, len(indices), self.rows[i]):
                    group = indices[start:start+self.rows[i]]
                    z = np.asarray(self.experts[i].logits(x[group]), dtype='<f4')
                    if z.shape != (len(group),) or not np.isfinite(z).all():
                        raise ValueError('invalid expert output')
                    output[group] = z

            active = sorted(set(map(int, np.unique(tasks))))
            if len(active) <= 1:
                for i in active:
                    run(i)
            else:
                with ThreadPoolExecutor(max_workers=min(self.workers, len(active))) as pool:
                    list(pool.map(run, active))
            self.predicted_rows += len(x)
            return output

    def stats(self):
        with self.lock:
            return {'mode': 'local', 'weight_bytes': self.weight_bytes, 'rows': self.predicted_rows,
                    'sent_bytes': 0, 'received_bytes': 0}

    def close(self):
        with self.lock:
            self.closed = True
            self.experts.clear()
            self.rows.clear()


class RemoteExpertPredictor:
    def __init__(self, router):
        self.router = router

    def predict(self, features, tasks):
        return self.router.predict(features, tasks)

    def stats(self):
        return {'mode': 'remote', 'endpoints': len(self.router.peers), **self.router.traffic.snapshot()}

    def close(self):
        self.router.close()


def build_predictor(config: DistributedConfig, *, loader=Expert.load, policies=None, key=None):
    if config.mode == 'local':
        return LocalExpertPredictor(load_models(config.models, loader, config.max_weight_bytes),
                                    workers=config.network.workers, max_rows=config.network.max_rows,
                                    max_weight_bytes=config.max_weight_bytes,
                                    max_activation_bytes=config.max_activation_bytes)
    if config.mode == 'remote':
        dim, routes = load_routes(config.routes_file)
        tls = ssl.create_default_context(cafile=config.ca_file) if config.ca_file is not None else None
        if tls is not None:
            tls.minimum_version = ssl.TLSVersion.TLSv1_2
        router = Router(routes, key_from_env(config.auth_env) if key is None else key,
                        dim=dim, tls=tls, target_ms=config.target_ms, policies=policies,
                        **config.network.kwargs())
        return RemoteExpertPredictor(router)
    raise ValueError('distributed expert execution is disabled')
