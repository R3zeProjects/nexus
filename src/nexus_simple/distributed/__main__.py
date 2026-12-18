"""Train, configure, serve, and execute independent numeric experts."""
import argparse
import json
from pathlib import Path

from .config import NetworkSettings, NodeConfig, DistributedConfig


def common(parser):
    parser.add_argument('--upload-mbps', type=float, default=0)
    parser.add_argument('--download-mbps', type=float, default=0)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--max-rows', type=int, default=4096)
    parser.add_argument('--timeout', type=float, default=30)
    parser.add_argument('--no-compression', action='store_true')
    parser.add_argument('--trusted-network', action='store_true')
    parser.add_argument('--auth-env', default='NEXUS_AUTH_KEY')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('train')
    p.add_argument('--output', default='models')
    p.add_argument('--seed', type=int, default=11)
    p.add_argument('--epochs', type=int, default=35)
    p.add_argument('--dim', type=int, default=12)
    p.add_argument('--hidden', type=int, default=32)
    p.add_argument('--count', type=int, default=4)
    p = sub.add_parser('routes')
    p.add_argument('--manifest', required=True)
    p.add_argument('--endpoint', action='append', required=True, metavar='ID=HOST:PORT')
    p.add_argument('--max-rows', type=int, default=4096)
    p.add_argument('--output', default='routes.json')
    p = sub.add_parser('serve')
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8000)
    p.add_argument('--expert', action='append', required=True, metavar='ID=FILE')
    p.add_argument('--weight-mib', type=int, default=256)
    p.add_argument('--activation-mib', type=int, default=64)
    p.add_argument('--cert')
    p.add_argument('--private-key')
    common(p)
    p = sub.add_parser('predict')
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--routes')
    group.add_argument('--expert', action='append', metavar='ID=FILE')
    p.add_argument('--input', required=True)
    p.add_argument('--output', default='predictions.npy')
    p.add_argument('--ca')
    p.add_argument('--target-ms', type=float, default=50)
    common(p)
    a = parser.parse_args()

    if a.command == 'train':
        from .training import train
        print(json.dumps(train(a.output, a.seed, a.epochs, a.dim, a.hidden, a.count), indent=2))
        return
    if a.command == 'routes':
        from .router import Endpoint
        manifest = json.loads(Path(a.manifest).read_text(encoding='utf-8'))
        versions = {e['id']: e['version'] for e in manifest['experts']}
        routes = {}
        for item in a.endpoint:
            expert_id, address = item.split('=', 1)
            i = int(expert_id)
            host, port = address.rsplit(':', 1)
            entry = Endpoint(host, int(port), bytes.fromhex(versions[i]), a.max_rows)
            routes.setdefault(str(i), []).append({'host': entry.host, 'port': entry.port,
                                                 'version': entry.version.hex(), 'max_rows': entry.max_rows})
        if set(map(int, routes)) != set(versions):
            parser.error('Provide at least one endpoint for every expert in the manifest')
        Path(a.output).write_text(json.dumps({'dim': manifest['dim'], 'routes': routes}, indent=2)+'\n', encoding='utf-8')
        return
    from .runtime import create_node, build_predictor
    network = NetworkSettings(upload_mbps=a.upload_mbps, download_mbps=a.download_mbps,
                              workers=a.workers, max_rows=a.max_rows, timeout_s=a.timeout,
                              compression=not a.no_compression, trusted_network=a.trusted_network)
    models = {}
    for item in getattr(a, 'expert', None) or []:
        i, path = item.split('=', 1)
        if int(i) in models:
            parser.error('Duplicate expert ID')
        models[int(i)] = path
    if a.command == 'serve':
        config = NodeConfig(models=models, host=a.host, port=a.port, network=network,
                            cert_file=a.cert, private_key_file=a.private_key, auth_env=a.auth_env,
                            max_weight_bytes=a.weight_mib*1024**2, max_activation_bytes=a.activation_mib*1024**2)
        with create_node(config) as node:
            print(json.dumps({'address': node.server_address, 'weight_bytes': node.weight_bytes,
                              'experts': {i: {'version': e.version.hex(), 'max_rows': node.rows[i]}
                                          for i, e in node.experts.items()}}), flush=True)
            try:
                node.serve_forever()
            except KeyboardInterrupt:
                pass
        return
    import numpy as np
    from contextlib import closing
    config = DistributedConfig(mode='remote' if a.routes else 'local', network=network,
                               routes_file=a.routes, models=models, ca_file=a.ca, auth_env=a.auth_env,
                               target_ms=a.target_ms)
    with closing(build_predictor(config)) as predictor:
        with np.load(a.input, allow_pickle=False) as f:
            z = predictor.predict(f['x'], f['t'])
            report = {'rows': len(z), **predictor.stats()}
            if 'y' in f:
                if f['y'].shape != z.shape:
                    raise ValueError('Invalid label shape')
                report['accuracy'] = float(np.mean((z > 0) == f['y']))
            np.save(a.output, z)
            print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
