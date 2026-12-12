# nexus-engine in nexus-simple

## Original Q5 without additional quantization

    from nexus_simple import NativeConfig, NexusSession
    cfg = NativeConfig.for_model("nexus-engine.exe", "original.gguf",
        weight_only="fused", threads=4, threads_batch=4)
    print(cfg.diagnose())
    with NexusSession(cfg) as session:
        row = session.generate("Describe a river.", chat=True, max_tokens=64,
            reuse=False, reset=True, cache=False)
        print(row["token_ids"], session.status()["weight_usage"])

Pass weight_only="reference" for the expanded F32 control. Both use native
CPU execution, original codes, F32 activations for encoded matrix products
and F32 attention KV. The factory disables repacking and sets both KV types.
With the plain constructor, explicitly pass repack=False, k_cache="f32" and
v_cache="f32". GPU placement, stripe transport, drafts and low-bit KV are
incompatible. See nexus/core/WEIGHT_ONLY.md. Without this explicit option
the compatibility examples below may use a low-bit activation conversion.

## Metadata-selected mode

    from nexus_simple import NativeConfig, NexusSession
    cfg = NativeConfig.for_model("nexus-engine.exe", "model.gguf")
    print(cfg.diagnose())  # metadata, not generation
    with NexusSession(cfg) as session:
        result = session.generate("Once upon a time,", max_tokens=64, cache=False)
        print(session.ready["selection"], result["output"])

NexusSession.auto(executable, model, **options) is the same lazy shortcut.
Exact NexusMemory lookups still bypass the native executable. Automatic mode
uses CPU unless a GPU memory budget is requested. For a Windows NVIDIA/Vulkan
profile, pass gpu_mib=3328, device="Vulkan0", threads=8, threads_batch=8.
This sets a ceiling, not a guarantee of placement or memory pressure.
NVIDIA monitoring is on by default for a GPU request. Disable telemetry
explicitly only if no NVIDIA meter is available; native bounds remain in force.

A family override such as variant="gpt" must agree with the reported
architecture. variant="generic" is an unverified compatible backend route;
variant="manual" keeps the legacy semantics. Options include cpu_stripes,
prefill_policy, persistent_pool and profile_cpu. Read the native DISPATCH.md
for exact semantics, including why the automatic checkpoint grid differs from
manual stride splitting. Keep profile_cpu=False during timing measurements.


## Existing manual interface

Install the native extra (psutil) and build nexus-engine from the matching
nexus_llama branch. The process does not open a port, install services or
download a model. Importing nexus_simple and pure exact-fact lookups need
neither psutil nor an executable. Existing HTTP adapters still work.

```python
import asyncio
from pathlib import Path
from nexus_simple import NativeConfig, NexusMemory, NexusSession

cfg = NativeConfig(Path("nexus-engine.exe"), Path("sample.gguf"), context=2048)
with NexusSession(cfg, namespace="notes") as s, NexusMemory(
    embed_provider="hash_offline", use_bpcn=False, vector_backend="memory"
) as memory:
    memory.ingest("The frequency of Sensor Zorb is 91 MHz.")
    result = s.ask(memory, "What is the frequency of Sensor Zorb?", allow_exact=True)
    assert result["output"] == "91 MHz" and s.pid is None
    chunks = []
    msg = s.generate("Reply with the single word Ready.", chat=True, max_tokens=8,
                     cache=False, on_token=chunks.append)
    assert "".join(chunks) == msg["output"]
    with s.as_rewriter(max_tokens=96, cache=False) as rew:
        print(asyncio.run(rew.rewrite("The meeting was postponed until Friday.", style="concise")))
    print(s.ready, s.status(), s.detail())
print(s.telemetry)
```

API: start() lazily creates a worker. generate() returns a protocol v1 dict.
chat() is the narrow deterministic LocalLLMReply adapter for RewritingEngine,
not an OpenAI server. ask() returns a fact only when allow_exact=True, a
short exact match exists, there is no system prompt and there are no active
intents; otherwise it calls the model with retrieved context. Mutation and
namespace are included in the fallback cache scope. This is not a cache of
probabilistic answers. The caller owns the session. A session serializes
requests; call cancel() from another thread for an in-flight generation.
Do not start a recursive request inside an on_token callback. status() and
reset() require a worker. suspend() stops the worker and releases allocations;
the next request reloads. recover(lower_pressure=True) explicitly closes and
restarts with smaller batches, disabled snapshots/answer cache and no extra
CPU repacking. It never replays requests. EngineError has reason, stage and
when available exit_code. Do not retry an already streamed request blindly.

Example one-device Windows configuration, not a measured result:

```python
cfg = NativeConfig(Path("nexus-engine.exe"), Path("model.gguf"),
    threads=8, threads_batch=8, gpu_mib=3328, device="Vulkan0",
    ram_reserve_mib=4096, gpu_reserve_mib=2048, scratch_mib=1024,
    split_experts=True, moe_cache_mib=1024, cpu_share_percent=25,
    vk_local_mib=4864, vk_memory="local", vk_nodes=64, repack=False)
```

The Vulkan ledger caps buffer allocations, not true process-dedicated VRAM.
working_mib is a cooperative check, not an OS limit. The default monitor
expects a single NVIDIA GPU and nvidia-smi when gpu_mib is positive. Other
devices can use telemetry=False with explicit device; the worker's native
controls still apply and no target acceptance claim is possible. Separate
detail() snapshots include process working set, Windows private commitment,
resident GGUF pages (mapped basename on Windows x64), pages shared with
another process, and Linux file/anonymous pages. Categories overlap.
A snapshot is not a peak. Private commitment is not physical memory. The
meter records the maximum working set and sampled WDDM process counters,
shared GPU bytes, three idle board samples and board peak/delta. An
unavailable/incomplete process counter is unknown, never inferred from
nvidia-smi board delta. Monitoring is sampled, not an allocation trace.

Run python -m nexus_simple.native_verify --help. --target hashes the exact
40,877,348,704-byte GGUF and requires matching SHA-256 before model startup.
This warms the filesystem: first = cold process/model, not a cold SSD test.
Warm repeat bypasses answer and prefix reuse. Internal TTFT excludes startup;
wall time is measured by the calling Python process. --workload separates raw
32-token decoding, distinct prompts, prefixes and duplicates. --reference
compares one upstream/Nexus/Nexus/upstream cycle with one identical harness,
not an HTTP server. No ratios on different outputs or unmatched GPU buffer
bytes; inspect placements as well. --seconds performs uncached rotating
label requests, including prefill in wall throughput. --require-target needs
--target --seconds 3600 or longer. Return 1 means an error, 2 means strict
technical checks failed or are unknown. Return 0 without --require-target
means measurements finished, not that the hardware target was met. Read
memory_5_5 separately from legacy and from human quality review.

Live CPU regressions: set NEXUS_ENGINE to the absolute binary path and
NEXUS_GGUF to the documented Qwen2.5 0.5B Q4_K_M fixture. Run
python -m pytest -q tests/test_native_engine.py. The optional Linux address
space failure test is restricted to that one child. No real GPU OOM is
induced.

## Opt-in verification, output and checkpoint policies

```python
from dataclasses import replace
strict = replace(cfg, graph_top1=True, verify_window=0,
                 answers_mib=0, reuse=False, snapshots_mib=0)
with NexusSession(strict) as s:
    data = s.generate("Write a story about a lighthouse.", chat=True,
                      max_tokens=128, reset=True, cache=False, reuse=False)
    print(data["token_ids"], data["decode_ms"], s.status())
history = replace(strict, reuse=True, snapshots_mib=256, slots=8,
                  snapshot_codec="delta", stride=32, checkpoint_decode=True)
with NexusSession(history) as s:
    r = s.generate("Write a story about a lighthouse.", chat=True,
                   max_tokens=128, reset=True, cache=False)
    check = s.audit_snapshots()
    if r["snapshots"] >= 2 and r["snapshots"] == check["verified"]:
        assert check["verified_bytes"] == r["snapshot_full_raw_bytes"]
        print(check["verified_bytes"] / r["snapshot_bytes"])
```

With graph_top1 the worker reads one int32 per logit row. This is not the
size of the model or the host/GPU working set. Inspect graph_top1_gpu_rows
for the actual reduction backend. On Vulkan, vk_tile_head=True is a separate
opt-in placement policy for large contiguous output heads. It does not
reserve a second copy, bypass allocation ceilings or force unsupported ops.

For repetitive output, replace(strict, verify_window=7, draft_min=4)
enables verified prompt lookup. Every proposed token is checked by the target
model. Batch math can still differ from the single-token path, so compare
complete IDs. The window must be below ubatch and cannot be combined with
decode checkpointing. The low-pressure retry profile reduces it if needed.
See nexus/core/HOTPATH.md in nexus_llama for controls and caveats.
Run tests/test_native_hotpath.py and tests/test_prefix_delta.py with the
same CPU fixture and worker environment variables described above.

For a measured CPU-only scheduler experiment, set cpu_stripes="adaptive"
on NativeConfig.for_model or NexusSession.auto. This requires a matching
native binary. No GPU or verification window may be requested in this mode.
Probe costs and decisions remain visible in result["transport"]. See
DISPATCH.md in the native source. The option is not a GPU acceleration claim.

## Float-only CPU execution

Use the convenience constructor to require a floating checkpoint. There
is no low-bit conversion or dequantization in this path:

    from nexus_simple import NativeConfig, NexusSession
    cfg = NativeConfig.for_model(worker, fp16_model, float_only=True,
                                 threads=4, threads_batch=4, answers_mib=0)
    print(cfg.diagnose())
    with NexusSession(cfg) as session:
        req = session.generate(prompt, chat=True, max_tokens=80,
                               reset=True, cache=False, reuse=False)
        print(req["output"], session.status()["fp_lane_calls"])

float_only defaults both KV types to f32 via for_model/auto. An explicit
non-f32 KV is rejected. Manual NativeConfig construction requires both
k_cache="f32" and v_cache="f32". The native validator requires every weight
type to be F16/F32 and rejects hybrid, MoE, and GPU execution in this
profile. Previous GGUF formats remain available only in compatibility
mode. Set fp_lane="stock" to isolate the new matrix-vector path. With
profile_cpu=True, status()["cpu_profile"]["decode"] provides a separate
multi-worker diagnostic. Do not mix it with speed measurements. See
nexus/core/FLOAT.md for the CPU kernel and precision boundaries.
