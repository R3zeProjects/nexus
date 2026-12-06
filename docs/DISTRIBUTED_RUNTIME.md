# Distributed numeric expert runtime

Adapted from `nexus-other` v0.8, source commit `75cf66d89579dd61d1b88d0b777ceea781a87343`. It provides independent CPU expert processes, not a distributed autoregressive LLM. A caller supplies an `(n, dim)` float32 feature matrix and an `(n,)` integer array of task IDs. Output is `(n,)` float32 logits in input order. The current reference expert is a small two-layer neural network. Independent, compatible replacement kernels may be implemented in C++/CUDA or another runtime and must preserve the declared numerical contract.

## Install and configure

```sh
python -m pip install -e '.[distributed]'
python -m nexus_simple.distributed train --output models --count 4 --epochs 35
python -m nexus_simple.distributed serve --expert 0=models/expert-0.npz --port 8001
```

Generate a shared authentication key with `python -c "import secrets; print(secrets.token_hex(32))"` and set `NEXUS_AUTH_KEY` in each participating shell before serving or remote inference. Never commit the key. Start the remaining expert processes on separate ports or on separate computers on a trusted private network. For non-loopback connections, configure verified TLS (`--cert` / `--private-key` on servers and `--ca` on the router), or explicitly opt into `--trusted-network` on an encrypted VPN. Do not expose this laboratory runtime directly to the Internet. The model archives and configuration paths are trusted inputs.

```sh
python -m nexus_simple.distributed routes --manifest models/manifest.json --endpoint 0=127.0.0.1:8001 --endpoint 1=127.0.0.1:8002 --endpoint 2=127.0.0.1:8003 --endpoint 3=127.0.0.1:8004 --output routes.json
python -m nexus_simple.distributed predict --routes routes.json --input models/sample.npz --output predictions.npy
```

For local execution without network or authentication, use `predict --expert 0=models/expert-0.npz ...` (provide every expert required by the task array). The `nexus-experts` console command is equivalent to `python -m nexus_simple.distributed`. The NXR2 wire framing, HMAC, model hashes, challenge and sequence validation remain compatible with upstream v0.8; the legacy NXR1 protocol is not adopted.

## Python API

```python
import numpy as np
from nexus_simple import (NexusEngine, NexusConfig, RetrievalSettings, BPCNSettings,
                          DistributedConfig, NetworkSettings)

cfg = NexusConfig(
    retrieval=RetrievalSettings(embed_provider='hash_offline'),
    bpcn=BPCNSettings(use_bpcn=False),
    distributed=DistributedConfig(
        mode='remote', routes_file='routes.json',
        network=NetworkSettings(upload_mbps=100, download_mbps=100,
                                workers=4, max_rows=4096, timeout_s=30),
        target_ms=50, auth_env='NEXUS_AUTH_KEY',
    ),
)
with NexusEngine(config=cfg) as engine, np.load('models/sample.npz', allow_pickle=False) as sample:
    logits = engine.predict_experts(sample['x'], sample['t'])
    print(engine.expert_stats())
```

Change only `DistributedConfig(mode='local', models={...})` to execute local model files; no text memory pipeline changes. Remote route files include exact SHA-256 model versions, supported batch limits and one or more endpoints per expert. Replicas must serve identical versions. No silent fallback to a different model occurs.

| Setting | Contract |
|---|---|
| `mode` | `disabled` (default), `local`, or `remote` |
| `routes_file` / `models` | route manifest for remote; expert ID to NPZ for local |
| `upload_mbps`, `download_mbps` | aggregate framed application bytes per process; 0 unlimited, minimum nonzero 0.01 Mbps |
| `workers` | bounded concurrency, not a CPU core reservation |
| `max_rows` | hard maximum per configured batch; frame and activation constraints also apply |
| `timeout_s` | socket I/O timeout, not an end-to-end deadline including pacing and retries |
| `target_ms` | advisory adaptive batch duration, not a latency guarantee |
| `compression` | optional lossless compression based on measured transfer savings |
| `trusted_network` | explicit opt-in to unencrypted non-loopback application traffic |
| `ca_file` | CA certificate for verified TLS client connections |
| `auth_env` | name of environment variable, not secret value |
| `max_weight_bytes`, `max_activation_bytes` | local predictor payload budgets; configure remote server limits via `NodeConfig` |

A Python server can be built with `create_node(NodeConfig(...))`, or the existing `Node` API can be used directly. `NetworkPolicies` allows trusted replacement of rate limiter, batching, compression policy, replica selection, stream, and connector factories while preserving NXR2. The factory signatures follow the default classes: `RateLimiter(mbps)`, `AdaptiveBatch(maximum, mbps, target_ms)`, `CompressionPolicy(enabled, byte_rate)`, `ReplicaSelector(count)`, `Stream(sock, key, tx, rx, traffic)`, `connect(host, port, timeout, tls, trusted)`. Replacement codecs must emit supported wire flags (raw or zlib) and exact payloads; a different wire protocol requires matching client and server implementations. Batch outputs and replica ordering are checked against configured bounds. A custom expert implements `ExpertModel` (`dim`, `version`, `weight_bytes`, `activation_bytes_per_row`, `logits(features)`) and must supply a content version matching its weights. Model version identity is not proof of correct remote computation.

## Scope and limitations

Resource budgets count arrays, not full RSS/VRAM, BLAS workspaces or TCP/TLS buffers. Rate caps pace framed application bytes, not Ethernet headers, retransmissions, or instantaneous NIC traffic. The remote mode incurs network overhead, and client CPU is not total cluster CPU. There is no learned expert router, discovery, LLM layer distribution, automatic collective training, or end-to-end hard deadline. GPU/VRAM and physical LAN/WAN still require hardware measurements.

`benchmarks/distributed_ab.py` trains four independent reference models, starts four subprocess servers per remote profile, checks numeric agreement and classification decisions, and records actual framed traffic and client CPU. Results are workload-specific and do not establish a universal speedup.
