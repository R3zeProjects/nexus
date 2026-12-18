**Existing Q5_K_M, no new quantization:** use --keep-weights on CPU.
See [WEIGHT_ONLY.md](WEIGHT_ONLY.md) first. The default compatibility
path may use low-bit activations and is not the strict route.

**Float CPU mode:** see [FLOAT.md](FLOAT.md) for the strict admission policy,
F32 KV, --fp-lane and multi-worker decode profiling. Low-bit examples below
are compatibility examples only, not a way to restore original weights.

# Automatic GGUF dispatch • nexus-engine

This is a resident local inference driver with one compiled llama/ggml runtime and
model-specific native execution plans. It does **not** substitute a different set
of weights, contact a hosted service, install hardware drivers or dlopen arbitrary
model plugins. A name such as "GPT" is not a request to an OpenAI API.

## Selection and API

    nexus-engine --list-variants
    nexus-engine --model file.gguf --diagnose
    nexus-engine --model file.gguf --auto
    nexus-engine --model file.gguf --variant gpt
    nexus-engine --model file.gguf --variant generic
    nexus-engine --model file.gguf --auto --gpu-mib 3328 --device Vulkan0

The default without a selector is manual for backward compatibility. --diagnose
runs the automatic policy unless a profile is forced. It reads GGUF metadata,
tensor dimensions/types/offsets and backend capabilities, without initializing
an inference context. Normal generation rejects a truncated file even if the
header was sufficient for a diagnosis. This is not a full model integrity scan.
Use standard GGUF v3 files from trusted sources, not arbitrary binaries. Split
files are not supported by this selector; manual loading remains separate.

JSONL protocol v1 is unchanged. Additive fields:

* diagnosis.selection and ready.selection: requested, variant, architecture,
  backend, device, CPU features, CPU kernel build, context, batch, ubatch, CPU
  stripes policy, pool, prefill policy, tiling, routing, metadata + reasons.
* metadata.file_type can be null; bytes_by_type and dominant_type_by_bytes
  refer to actual tensors, not the file name. Eligible matvec counts are static
  candidates before repacking, offload, batching, scheduler fusion or operator
  fallback. They are **not** counts of optimized operations.
* ready.cpu_stripes, ready.persistent_pool and ready.profile_cpu report binding
  success. status.cpu_stripe_calls is a measured counter. status.cpu_profile is
  null unless explicitly enabled. Vulkan large_vocab_top1_workgroup describes
  a created specialization, not usage. Check graph_top1_gpu_rows too.
* process_startup_ms is measured by the Python client; first request after load
  does not imply cold SSD or OS caches. Each worker loads one file and owns one
  context. The CPU pool outlives that context, never a global process pool.

## Routing table

* qwen: Qwen through Qwen3.5 variants listed by --list-variants. Qwen2.5
  actually generated on CPU. Mixed Q5_0 + Q8_0 uses the regular dynamic
  scheduler in multithreaded auto mode. The CPU dot itself may use the new
  masked high-bit unpack even without static stripes.
* qwen4: only qwen4exp. Under a GPU budget, no explicit layer count and an
  expert pack, prefer dense trunk before offloading whole packs, no repack.
  Routed tensors and recurrent state are not treated as ordinary dense KV.
  Tested metadata only on the exact Qwen4Exp header, not its weights.
* gpt: local GPT-2, GPT-J, GPT-NeoX and gpt-oss architectures as recognized by
  the linked runtime. GPT-2 tested using completion, not a chat template. Public
  model format support does not imply access to any closed weights.
* llama: llama, llama4 and named Mistral variants. Tested SmolLM2 and stories15M
  with architecture llama. Tiny models without explicit --threads use up to 2
  decode threads to avoid barriers. Explicit CPU thread counts win.
* gemma and phi: explicit but not model-certified here. state and moe handle
  otherwise unmatched stateful or routed architectures. generic: conservative
  unverified backend path, no automatic top-1, expert split or private stripes.
  The runtime is still authoritative for tensor support.
* The known-architecture count includes non-generative backends and is never
  a count of working models. Unknown names, recognized non-causal encoders,
  diffusion or auxiliary assets and wrong family overrides return a clear
  error. A forced generic route cannot bypass these checks. Image generation
  itself belongs to nexus-image; these GGUF plans concern the text worker.

Registry::add in dispatch.hpp is the compiled extension point. For example,
after creating Registry::standard(), call registry.add({"lab",{"bloom"},
Plan::transformer}) and pass registry into nx::dispatch::apply. Duplicate
identifiers and architecture bindings are rejected. The backend must already
implement that architecture. New rules must be paired with an integration test.

## Actual execution

No GPU budget means CPU. With a positive cap, discover a supported discrete
device, preferring Vulkan. An explicitly requested device is not silently
replaced. If no GPU exists, only a non-pinned, policy-free request may fall
back to CPU. Existing reserve and allocator checks still apply. Explicit
--gpu-layers suppresses automatic expert placement and head tiling so placement
can be matched against the reference. An explicit user tiling override is
separate. Eligible Vulkan vocabulary projection uses q5_K, q6_K or q8_0.
The new greedy reduction is only for tagged float32 rows of at least 8192
logits. A second pipeline uses device limits to choose 128/256/512 work items;
the regular shader remains in place for small or non-Nexus calls. CPU
and Vulkan top-1 avoid transferring every full output row to the host. Vulkan
allocation, transfers and scheduling still run through ggml and the driver.

The CPU backend changes are compiled, not selected by renaming the model.
The regular dot kernels unpack Q4_K/Q5_K scales using AVX2, use VNNI on
eligible builds, and on AVX-512 BW/VL process the Q5_0 high bit as a mask.
Q4_0/Q5_0/Q8_0 loops are unrolled without changing the order of fp32
accumulation. Greedy selection has AVX-512, AVX2, SSE2 and scalar variants.
Optional --cpu-stripes on privately prepares a single quantized activation,
splits output rows on 16-element boundaries and bypasses a shared scratch
barrier. It is not suitable for every workload. Each worker needs bounded
stack scratch (under 16 KiB for the vector buffers, plus call frames).
Only 256–4096-wide supported weights, one vector, dense contiguous layouts
and recognized block types qualify. Scaled, unsupported, batched and routed
shapes use the ordinary operators. On VNNI, the optional 32-value-block path
shares activation corrections between pairs of rows. A signed-byte exception
falls back to the original dot routine.

Multithreaded static bands regressed in a measured pilot. Auto deliberately
preserves dynamic chunks for multis and mixed small-block models. Single-thread
K-only candidates with a known x86 implementation remain eligible. Set
--cpu-stripes off to avoid static bands entirely. This disables the row-band
schedule, not the selected build's instruction set. Build on the target
architecture. An executable built with -march=native on a newer CPU cannot
be made portable by toggling a runtime flag. A separate AVX2 compile was
tested, not Ryzen performance.

--profile-cpu enables cumulative worker-0 graph and per-format timings at
existing barriers; use only for diagnosis. Includes prefill and graph wait,
not total CPU across cores. Single-vector MUL_MAT does not include
MUL_MAT_ID. The optional profile script compares Nexus modes, not upstream.
No speed claims are based on the instrumented measurements.

## Snapshots and exactness

--prefill-policy native preserves the regular batching of a cold prompt.
If many stride boundaries fall inside one prefill batch, checkpointing is
coalesced at the natural boundary; decode checkpoints still follow the
requested stride. This is the automatic default. --prefill-policy stride
splits prefill at every stride, as manual mode historically did. On some
quants this changes which GEMM/GEMV path is used and can change token IDs,
even with raw snapshots. The delta codec reconstructs serialized state
exactly; that is not a promise of invariant floating-point inference across
batch geometries, backends, replays or changed weights. Keep the same grid
when comparing raw with delta. No verifier window is selected automatically.

Regression coverage: test-nexus-dispatch exercises classification, overrides,
capability fallback, context limits and binding extension; test-nexus-stripes
compares graph outputs across six quant types, odd rows, threads and fallback
layouts. The Python native tests cover renaming a file, bad inputs, mismatch,
lazy memory, checkpoint integrity and real multi-family completion.

## Optional feedback-controlled CPU row transport

    nexus-engine --auto --model file.gguf --cpu-stripes adaptive

Use NativeConfig.for_model(executable, model, cpu_stripes="adaptive") in Python.
This is experimental and CPU-only, not a GPU transfer or a change to GGUF
weights. It does not become the default simply because a model belongs to a
given family. --cpu-stripes off selects the normal queued chunks. --cpu-stripes
on forces worker-private activation quantization and static row bands where
a supported non-batched operation is available. The feedback mode can change
this choice between completed single-token CPU graphs. Unsupported operations
remain on ordinary ggml operators. Forced GPU offload and speculative windows
are rejected with this opt-in control to avoid asynchronous and shape confounds.

Each fresh request starts in dynamic mode. The controller measures two ABBA
quads of **actual consecutive** decode steps, not replays. Static lanes must
win both quads and improve the median step time by 10% before switching. A
2% hold margin prevents rapid oscillation. The next probe is postponed for
192 useful steps if static is more than 30% slower; otherwise it is postponed
for 64. Every 32 steps the worker checks host headroom; under a 16 MiB floor
or 64 KiB per worker, whichever is larger, it suppresses private stripes.
Existing hard memory checks still have priority. The policy does not alter
the batch geometry, K/V or output order. Worker state changes only after
llama_synchronize. The control object is fixed-size and reset on every call.

The result contains transport.{steps, bands_steps, dynamic_steps, probes,
rounds, lane_switches, pressure_steps, selected, probe_dynamic_us,
probe_bands_us, estimated_trial_tax_us}. The last metric is an estimate based
on the difference of the two medians in an eight-step probe, not a per-token
counterfactual. Probe and switch overhead remain charged to elapsed decode.
A trial may stay on a slower path when CPU load changes. Run transport.py to
compare against both fixed controls and a fresh upstream worker. The default
auto policy remains conservative; do not describe an improvement over the
deliberately forced static alternative as an improvement over llama.cpp.
