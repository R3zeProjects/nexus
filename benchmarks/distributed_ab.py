"""Independent-process numeric expert A/B; actual loopback traffic, not a physical LAN."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import platform
import queue
import secrets
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import ExitStack, closing

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from nexus_simple.distributed.config import DistributedConfig, NetworkSettings
from nexus_simple.distributed.runtime import build_predictor
from nexus_simple.distributed.expert import Expert
from nexus_simple.distributed.training import train


def start_node(model, expert_id, network, env, stack):
    command = [sys.executable, '-m', 'nexus_simple.distributed', 'serve', '--port', '0',
               '--expert', f'{expert_id}={model}', '--workers', str(network.workers),
               '--max-rows', str(network.max_rows), '--upload-mbps', str(network.upload_mbps),
               '--download-mbps', str(network.download_mbps)]
    if not network.compression:
        command.append('--no-compression')
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, env=env)
    def stop():
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill(); process.wait()
        process.stdout.close(); process.stderr.close()
    stack.callback(stop)
    ready = queue.Queue()
    threading.Thread(target=lambda: ready.put(process.stdout.readline()), daemon=True).start()
    try:
        line = ready.get(timeout=20)
    except queue.Empty as error:
        raise RuntimeError('node startup timed out') from error
    if not line:
        raise RuntimeError('node did not report readiness')
    return json.loads(line)


def measure(predictor, x, t, expected, labels, repeats, name):
    np.testing.assert_allclose(predictor.predict(x, t), expected, atol=1e-5, rtol=1e-5)
    rows = []
    for _ in range(repeats):
        before = predictor.stats()
        wall = time.perf_counter(); cpu = time.process_time()
        result = predictor.predict(x, t)
        cpu_ms = (time.process_time()-cpu)*1000
        wall_ms = (time.perf_counter()-wall)*1000
        after = predictor.stats()
        np.testing.assert_allclose(result, expected, atol=1e-5, rtol=1e-5)
        np.testing.assert_array_equal(result > 0, expected > 0)
        rows.append(dict(mode=name, wall_ms=wall_ms, client_cpu_ms=cpu_ms,
                         tx=after['sent_bytes']-before['sent_bytes'], rx=after['received_bytes']-before['received_bytes'],
                         accuracy=float(np.mean((result > 0) == labels)), max_abs=float(np.max(np.abs(result-expected)))))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--out', type=Path, default=Path('artifacts/distributed_ab.json'))
    a = p.parse_args()
    if min(a.epochs, a.repeats) < 1:
        p.error('epochs and repeats must be positive')
    env = dict(os.environ, NEXUS_AUTH_KEY=secrets.token_hex(32), OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    key = env['NEXUS_AUTH_KEY'].encode()
    rows = []
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        manifest = train(root, seed=11, epochs=a.epochs, dim=12, hidden=32, count=4)
        paths = {e['id']: str(root/e['file']) for e in manifest['experts']}
        with np.load(root/'sample.npz', allow_pickle=False) as data:
            x, tasks, labels = data['x'], data['t'], data['y']
        expected = np.empty(len(x), dtype='f')
        for i, path in paths.items():
            mask = tasks == i
            expected[mask] = Expert.load(path).logits(x[mask])
        with closing(build_predictor(DistributedConfig(mode='local', models=paths))) as local:
            rows.extend(measure(local, x, tasks, expected, labels, a.repeats, 'local'))
        for name, cap, compression in [('unlimited_raw', 0, False), ('10mbps_raw', 10, False),
                                       ('10mbps_adaptive', 10, True)]:
            network = NetworkSettings(upload_mbps=cap, download_mbps=cap, compression=compression)
            with ExitStack() as stack:
                routes = {}
                for i, model in paths.items():
                    node = start_node(model, i, network, env, stack)
                    info = node['experts'][str(i)]
                    host, port = node['address']
                    routes[str(i)] = [{'host': host, 'port': port, 'version': info['version'], 'max_rows': info['max_rows']}]
                route_file = root/'routes.json'
                route_file.write_text(json.dumps({'dim': manifest['dim'], 'routes': routes}), encoding='utf-8')
                cfg = DistributedConfig(mode='remote', routes_file=route_file, network=network)
                remote = stack.enter_context(closing(build_predictor(cfg, key=key)))
                rows.extend(measure(remote, x, tasks, expected, labels, a.repeats, name))
    summary = {mode: {k: statistics.median(r[k] for r in rows if r['mode']==mode)
                      for k in ('wall_ms','client_cpu_ms','tx','rx','accuracy','max_abs')}
               for mode in dict.fromkeys(r['mode'] for r in rows)}
    data = dict(system=platform.platform(), python=platform.python_version(), numpy=np.__version__,
                rows_per_request=len(x), epochs=a.epochs, independent_nodes=4, rows=rows, summary=summary,
                note='Client CPU only; network measurements are framed application bytes on loopback. Timing excludes training, startup, and warmup.')
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(data, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))

if __name__ == '__main__':
    main()
