**Existing Q5_K_M, no new quantization:** use --keep-weights on CPU.
See [WEIGHT_ONLY.md](WEIGHT_ONLY.md) first. The default compatibility
path may use low-bit activations and is not the strict route.

For the float-only CPU path, start with [FLOAT.md](FLOAT.md). Use an original
floating GGUF. Older mixed-quantization examples are retained for compatibility.

# nexus-engine • resident JSONL worker, protocol v1

Read [DISPATCH.md](DISPATCH.md) for automatic GGUF routing, CPU/Vulkan kernels,
strict fallback, diagnostics and the native checkpoint policy.

The public process is `nexus-engine`. The branch stays `nexus_llama`.
This is a low-level implementation on this fork of llama.cpp / ggml, **not**
a clean-room model runtime, a replacement GPU driver, nor an HTTP server.
Existing llama-server, llama-cli, C bindings and their options remain separate.
Both model and context params have a new trailing Boolean field; rebuild
native consumers from the same headers and libraries. Never mix DLL revisions.

See [HOTPATH.md](HOTPATH.md) for graph top-1, optional tiled Vulkan head,
verified lookahead, and lossless raw/delta checkpoint history.

## Build and direct use

CMake 3.24+, C++17 and a matching target toolchain. Enable LLAMA_NEXUS,
LLAMA_NEXUS_CORE, LLAMA_NEXUS_SIMPLE_BINDINGS and NEXUS_BUILD_TESTS.
Add GGML_VULKAN=ON with the Vulkan SDK (glslc and SPIRV-Headers) for Vulkan.
Build target nexus-engine. Use Release. CPU-only is the default when no weight
budget is requested; it needs neither Vulkan nor a GPU monitor.

    nexus-engine --version
    nexus-engine --list-devices
    nexus-engine --probe-vulkan Vulkan0
    nexus-engine --model /models/sample.gguf --threads 4 --ctx 2048

The Vulkan probe runs without a GGUF. It round-trips a real 16 KiB ggml tensor,
then intentionally requests 65 MiB against a 64 MiB cap. A diagnostic from
the backend is expected. Success requires a rejected request, a freed buffer,
a second successful allocation, queue settings and byte equality. Do not treat
it as a model performance or full VRAM test.

One UTF-8 JSON object per line on stdin (max 1 MiB); only JSONL on stdout,
diagnostics on stderr. One model/context/sequence and one synchronous request
at a time. Use separate workers for parallel independent histories. Initially
a ready record (version 1) or fatal record and exit 2. Examples:

    {"id":1,"op":"generate","namespace":"editor","prompt":"Return the word Ready.","chat":true,"max_tokens":12,"cache":false,"reuse":true,"timeout_ms":90000,"stream":true}
    {"id":2,"op":"status"}
    {"id":3,"op":"reset"}
    {"op":"quit"}

* Non-quit replies preserve string/integer id. Optional delta events carry
  byte arrays, not UTF-8 fragments. Use an incremental decoder. The result
  contains output, token_ids, finish_reason, input_tokens, generated_tokens,
  prompt_tokens_evaluated, reused_tokens, generator_calls, path, ttft_ms,
  elapsed_ms, decode_ms and cache state. TTFT is internal request time, not
  process startup. A hit returns the original token IDs, no new model tokens,
  no generator call and null TTFT. It emits no deltas. The Python bridge
  delivers cached text once to the callback. Token rate excludes cache hits.
* Raw prompt by default. chat=true uses the model's llama chat template,
  optional system. Greedy only. SSE2 direct top-1 over raw logits (scalar
  fallback) preserves the earliest maximum; --stock-greedy uses the generic
  sampler chain. This fast path is not a sampler for temperature, penalties,
  grammars, tools, multimodal inputs or constrained decoding.
* Reuse requires equality of token IDs, not semantic similarity. Answer LRU
  also keys on the requested length. Namespace switch or reset clears answer,
  KV and snapshot state. `reuse:false` bypasses reuse for this request;
  `cache:false` still allows prefix reuse. `--no-reuse` disables both.
  Up to 128 retained answers, --answers-mib 8 by default. Budget counts
  retained payloads, not allocator or transient process overhead.
* The final input token is always evaluated for logits. Simple causal models
  allow llama_memory_seq_rm with position checks. Never splice SWA, hybrid
  or recurrent histories. Optional --snapshots-mib N --slots 3 --stride 128
  (off by default) saves bounded complete llama_state_seq_get_data states.
  Filter every prefix against the new token stream; preserve a chain root
  with the MIT policy documented in strata/NOTICE.md. `restore_only:true`
  tests full checkpoint restoration without KV trim. Mismatch discards the
  state and replays tokens. A snapshot can cost more than replay; exact Qwen4
  state compatibility and benefit need testing. Snapshots never go to disk.
* Error replies include reason. Generation failures clear history. CPU abort
  callback plus chunk boundaries inspect deadline/cancel file; GPU work
  already submitted may finish. The parent watchdog discards a hung child.
  After a failing callback, broken stream, worker death or shutdown there is
  no automatic duplicate request. A later request may create a new worker.
  A nonzero process exit is not itself proof of OOM.

## What is actually controlled

1. **Compute.** --threads / --threads-batch set llama thread counts,
   --ctx / --batch / --ubatch control sequence and graph dimensions;
   --k-cache / --v-cache request f16 (default), q8_0 or q4_0. Quantized V
   enables flash attention; incompatible backend or geometry may reject the
   context. Quantization can change outputs. --no-repack disables extra CPU
   buffer types. The OS chooses physical cores and memory residency.
2. **Model placement.** --gpu-mib N enables one selected discrete ggml GPU.
   --device Vulkan0 (or another device from --list-devices) pins that backend,
   no silent fallback to a different device. Absent selection uses ggml's
   first GPU. Verify the description before benchmarking. Free headroom
   from ggml_backend_dev_memory is reduced by --gpu-reserve-mib 2048 and
   --scratch-mib 1024 before admitting weights. Insufficient capacity fails.
   On Vulkan the reported free bytes can be heap *size* if EXT_memory_budget
   is absent. The Python NVIDIA monitor adds a conservative preflight check.
3. **Tensor plan.** Default: original contiguous layer planner. With
   --split-experts, native loader inspects the exact Qwen4Exp GGUF tensor
   names and byte sizes, reserves the dense vocabulary head, packs the
   dense trunk tail, then entire routed-expert bundles from the tail. Host
   packs use CPU buffer selection in llama-model-loader.cpp before allocation.
   Other architectures, conflicting overrides, MTP and tensor split are not
   silently accepted. PLE input gathers are not counted as recurrent blocks.
   --moe-cache-mib N deducts an explicit sub-budget from available weights
   and requests the backend's experimental expert cache;
   --cpu-share-percent P requests a CPU share of cache misses. The share and
   cache size are requests, not measured hit rates. Context bytes include
   the cache. Kernel choice, actual execution location for unsupported ops,
   host paging, staging and expert dispatch remain backend/driver decisions.
4. **Vulkan allocation.** See ggml/include/ggml-nexus-vk.h. Two versioned
   ggml registry hooks configure a per-device ledger *before* logical device
   creation and read a synchronized snapshot. For ordinary device buffers
   --vk-memory local requires DEVICE_LOCAL; mapped additionally requires
   HOST_VISIBLE and HOST_COHERENT, no automatic downgrade; auto preserves
   upstream choices. Imports and staging honor their own compatible flags.
   MemoryTypeBits and actual heap index derive from the device. Before the
   two vkAllocateMemory paths in ggml-vulkan-buffers.cpp, the exact allocation
   size is checked against --vk-local-mib and --vk-host-mib (nonlocal heaps)
   independently. Zero means observe without that ceiling. These are aggregate
   class limits on *this backend's buffer allocations*, not limits on a driver,
   graphics applications, CPU private memory, other GPUs or WDDM dedicated
   usage. Charges commit only on success and retire at vk_buffer_struct
   destruction after destroy/free. Single-worker, single-device target.
   Counters: live and peak bytes per heap and class, memory type bit masks,
   successful allocations, frees and rejected candidate allocations.
5. **Queues and lifetime.** --vk-queue auto|compute|transfer selects the
   backend's async-copy route. A single physical queue aliases the transfer
   path and reports async_transfer=false. --vk-nodes N sets the graph submit
   threshold (0 keeps backend default). Reports actual compute and transfer
   families, logical nonempty ggml_vk_submit batch counts and the memory
   budget extension flag. These counts do not measure API calls made elsewhere
   or bus bytes. --sync-chunk calls llama_synchronize after each process
   batch. Status and reset synchronize before snapshot/reuse. The backend
   still creates queues, records barriers and commands, owns semaphores and
   fences, and implements transfers. No custom GPU kernels or raw queue handles
   are exposed. A missing requested Vulkan extension fails explicitly.
6. **Host pressure.** --ram-reserve-mib and --working-mib are cooperative
   stop checks at admission, load callbacks and evaluation boundaries.
   A transient allocation can overshoot. They do not artificially trim the
   OS cache or lock pages and cannot guarantee a peak. Process shutdown
   releases the model, context, caches and device resources. The operating
   system may retain clean filesystem pages outside the process.

## Actual versus requested

Inspect ready.layers for logical bytes grouped by actual backing buffers;
ready.buffers separately splits model/context/compute bytes. Do not add these
to Vulkan allocations, host RSS or driver usage. Inspect ready.vulkan and
status.vulkan separately for the loaded device's ledger, and the external
meter for working set, private commit, file-backed/shared pages and sampled
process- and device-level counters. Unknown is not zero.

For upstream comparisons, configure this directory as a standalone CMake
project with NEXUS_REFERENCE_SOURCE pointing at an unmodified official
ggml-org/llama.cpp checkout. It links the same protocol and cache policies to
that library, using its stock greedy chain, no Nexus loader or Vulkan controls.
--gpu-layers must be explicit there and its weight budget field is only a
preflight estimate, not enforced by upstream. Compare matched placements,
tokens, batching, context and device. This is not a stock server benchmark.
