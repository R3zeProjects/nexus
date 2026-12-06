"""Persistent connections, bounded batches, and version-safe replica failover."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
import threading
import time

import numpy as np

from .optimization import decode
from .transport import HELLO, REQUEST, RESPONSE, MAX_PAYLOAD, Traffic
from .policies import NetworkPolicies


@dataclass(frozen=True)
class Endpoint:
    host: str
    port: int
    version: bytes
    max_rows: int = 4096

    def __post_init__(self):
        if not self.host or not 1 <= self.port <= 65535 or len(self.version) != 32 or self.max_rows < 1:
            raise ValueError('Invalid endpoint')


class Peer:
    def __init__(self, endpoint, key, tx, rx, traffic, timeout, tls, trusted, compress, policies=None):
        self.endpoint, self.key = endpoint, key
        self.tx, self.rx, self.traffic = tx, rx, traffic
        self.timeout, self.tls, self.trusted = timeout, tls, trusted
        self.policies = policies or NetworkPolicies()
        self.codec = self.policies.compression(compress, tx.rate)
        self.stream, self.seq, self.nonce = None, 0, None
        self.lock = threading.RLock()

    def close(self):
        with self.lock:
            if self.stream is not None:
                self.stream.close()
                self.stream = None

    def request(self, expert, version, x):
        with self.lock:
            try:
                if self.stream is None:
                    e = self.endpoint
                    sock = self.policies.connect(e.host, e.port, self.timeout, self.tls, self.trusted)
                    try:
                        self.stream = self.policies.stream(sock, self.key, self.tx, self.rx, self.traffic)
                    except BaseException:
                        sock.close()
                        raise
                    kind, self.nonce, seq, i, v, rows, flag, data = self.stream.receive()
                    if (kind, seq, i, v, rows, flag, data) != (HELLO, 0, 0, bytes(32), 0, 0, b''):
                        raise ValueError('Invalid server hello')
                    self.seq = 0
                self.seq += 1
                began = time.monotonic()
                flag, payload = self.codec.pack(x.astype('<f4', copy=False).tobytes())
                self.stream.send(REQUEST, self.nonce, self.seq, expert, version, len(x), flag, payload)
                kind, nonce, seq, i, actual_version, rows, flag, data = self.stream.receive()
                if (kind, nonce, seq, i, actual_version, rows) != (RESPONSE, self.nonce, self.seq, expert, version, len(x)):
                    raise ValueError('Response does not match request')
                z = np.frombuffer(decode(flag, data, len(x)*4), dtype='<f4').copy()
                if not np.isfinite(z).all():
                    raise ValueError('Non-finite response')
                self.codec.observe(len(payload)+len(data), time.monotonic()-began)
                return z
            except (OSError, ValueError, OverflowError):
                self.close()
                raise


class Router:
    def __init__(self, routes, key, *, dim, upload=0, download=0, workers=4, max_rows=4096,
                 target_ms=50, timeout=30, tls=None, trusted=False, compress=True, policies=None):
        if (dim < 1 or workers < 1 or max_rows < 1 or not routes or len(key) < 32
                or not math.isfinite(timeout) or timeout <= 0 or MAX_PAYLOAD // (4*dim) < 1):
            raise ValueError('Invalid router configuration')
        self.dim, self.workers = dim, workers
        self.policies = policies or NetworkPolicies()
        self.tx, self.rx, self.traffic = self.policies.rate_limiter(upload), self.policies.rate_limiter(download), Traffic()
        self.routes, self.batches, self.peers, self.selectors = {}, {}, {}, {}
        caps = [r for r in (upload, download) if r > 0]
        cap = min(caps) if caps else 0
        for i, endpoints in routes.items():
            if not isinstance(i, int) or not 0 <= i < 2**32 or not endpoints or len({e.version for e in endpoints}) != 1:
                raise ValueError('Replicas must share an expert ID and exact weight version')
            self.routes[i] = []
            for e in endpoints:
                address = (e.host, e.port)
                if address not in self.peers:
                    self.peers[address] = Peer(e, key, self.tx, self.rx, self.traffic, timeout, tls, trusted, compress, self.policies)
                self.routes[i].append((self.peers[address], e.version))
            self.selectors[i] = self.policies.replicas(len(endpoints))
            self.batches[i] = self.policies.batch(min(max_rows, MAX_PAYLOAD//(4*dim), *(e.max_rows for e in endpoints)), cap, target_ms)
        self.max_batch_rows = {i: min(max_rows, MAX_PAYLOAD//(4*dim), *(e.max_rows for e in endpoints))
                               for i, endpoints in routes.items()}
        self.closed = False
        self.lock = threading.Lock()

    def predict(self, x, tasks):
        with self.lock:
            if self.closed:
                raise RuntimeError('Router is closed')
            return self._predict(x, tasks)

    def _predict(self, x, tasks):
        x, tasks = np.asarray(x, dtype='<f4'), np.asarray(tasks)
        if (x.ndim != 2 or x.shape[1] != self.dim or tasks.shape != (len(x),)
                or tasks.dtype.kind not in 'iu' or not np.isfinite(x).all()
                or not set(map(int, np.unique(tasks))) <= self.routes.keys()):
            raise ValueError('Invalid input or task IDs')
        output = np.empty(len(x), dtype='<f4')

        def run(expert):
            indices = np.flatnonzero(tasks == expert)
            peers, policy = self.routes[expert], self.batches[expert]
            start = 0
            selector = self.selectors[expert]
            while start < len(indices):
                rows = policy.rows(4*(self.dim+1))
                if type(rows) is not int or not 1 <= rows <= self.max_batch_rows[expert]:
                    raise ValueError('batch policy violates configured row limits')
                group = indices[start:start + rows]
                began = time.monotonic()
                completed = False
                order = list(selector.order())
                if not order or len(order) > len(peers) or len(set(order)) != len(order) or any(type(i) is not int or not 0 <= i < len(peers) for i in order):
                    raise ValueError('invalid replica order')
                last = None
                for index in order:
                    peer, version = peers[index]
                    for _ in range(2):
                        attempt_start = time.monotonic()
                        try:
                            output[group] = peer.request(expert, version, x[group])
                            selector.success(index, len(group), time.monotonic()-attempt_start)
                            completed = True
                            break
                        except (OSError, ValueError, OverflowError) as error:
                            last = error
                    if completed:
                        break
                    selector.failure(index)
                if not completed:
                    raise ConnectionError(f'No available replica for expert {expert}') from last
                policy.observe(len(group)*4*(self.dim+1), time.monotonic()-began)
                start += len(group)

        active = sorted(set(map(int, np.unique(tasks))))
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            list(pool.map(run, active))
        return output

    def close(self):
        with self.lock:
            self.closed = True
            for peer in self.peers.values():
                peer.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
