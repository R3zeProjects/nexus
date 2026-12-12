# Read the existing GGUF, never quantize its inputs

Use **--keep-weights** (alias **--weight-only fused**) on the CPU worker.
For the same arithmetic without SIMD weight streaming use
**--weight-only reference**. Both are Nexus policies, not unmodified
llama.cpp. The default off preserves legacy callers, including ordinary
ggml kernels that may internally convert activations to Q8. Off is NOT
eligible for a no-additional-quantization test on a Q-model.

    nexus-engine --model file.gguf --keep-weights --diagnose
    nexus-engine --model file.gguf --keep-weights --threads 4 --threads-batch 4
    {"op":"generate","prompt":"Describe a river.","chat":true,"max_tokens":64,"reset":true,"cache":false,"reuse":false}
    {"op":"status"}

Or use the installed nexus-simple adapter:

    from nexus_simple import NativeConfig, NexusSession
    cfg = NativeConfig.for_model("nexus-engine.exe", "file.gguf",
        weight_only="fused", threads=4, threads_batch=4)
    print(cfg.diagnose())
    with NexusSession(cfg) as session:
        out = session.generate("Explain a solar eclipse.", chat=True,
            max_tokens=64, reset=True, cache=False, reuse=False)
        print(out["token_ids"], session.status()["weight_usage"])

This is a way to preserve the **existing** numbers in Q5_K_M and mixed
GGUFs. It does not restore pre-quantization weights. Never convert an
already rounded model to FP16 to simulate an original float model.

## What is controlled

* Metadata admission inspects the actual set of tensor types. F32/F16
  remain native. BF16 is widened directly to F32 for matrix products;
  this avoids ggml's normal BF16 activation conversion. Stored Q4_0,
  Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K and Q6_K are decoded directly.
  Q8_0 in the file is a weight type, **not** a new Q8 activation.
* A persistent CPU pool is required. F32 attention K and V are explicit,
  flash attention disabled. No additional packed model buffer, no draft
  verification, no legacy stripes, no accelerator fallback. GPU budget
  or placement, non-F32 KV, extra weight packing in the Python adapter
  and incompatible flags fail. On a build lacking the fused SIMD kernel
  diagnosis switches to the F32 reference, with a reason; the benchmark
  refuses to call this an accelerated path.
* Before graph execution, check computed tensor types, product operands,
  strides, shapes, bounds and scale semantics. For encoded matrices, only
  F32 activation and result vectors are accepted. Unsupported representations
  fail instead of calling the backend's activation quantizer. The CPU entry
  intercepts dense MUL_MAT and routed MUL_MAT_ID before the extra-buffer
  and integer-dot dispatch. K is limited to 16,384, row scratch to
  65,536 bytes per worker (256 KiB for four). This does **not** bound
  all runtime allocations: ggml may still reserve workspace, plus context,
  mapped files, OS pages, driver memory and recurrent model state.
* Non-matmul model operations retain their original semantics. F32 KV here
  refers to attention caches, not a promise about every hybrid GDN buffer
  or internal floating-point mask. No claim is made about unsupported
  third-party backends. Do not mix libraries or headers from different builds.

## Kernel and validation

The reference calls ggml's existing to_float once per row then
ggml_vec_dot_f32; dense prefill reuses this row across columns. The
fast path loads codes and scales, widens in registers and multiplies
by the original F32 activations. For Q5_K a 32-element subgroup has
weight = d * subgroup_scale * (low_nibble + 16 * high_bit)
         - dmin * subgroup_min.
The subgroup and code factors are small integers; finite binary16
scales times them fit the binary32 significand before the affine sum.
No second quantization, integer activation pack, LUT rounding, sparse
approximation, or statistical calibration. Each final activation FMA is
separate from the affine expansion. Four vector accumulator chains and
the local ggml reduction order are preserved within an ISA. AVX2/FMA
and AVX-512 variants use their own vector width; do not assume cross-ISA
bitwise identity. Partial tiles, BF16 and ineligible vector widths use
the same F32 reference. Dense multi-column prefill now shares rectangular blocks of eligible
rows and columns in the existing F32 scratch. See [FACTORS.md](FACTORS.md)
for current accounting and [TILES.md](TILES.md) for the prior version
and isolated shader audit.

Jobs are 16-row tiles of a selected source slice. Routed operations read
only the experts named in the current ID tensor. A masked -1 is zero;
an out-of-range ID refuses the graph, including scaled operations.
Counters in status.weight_usage are cumulative: graphs_checked, products,
routed_products, fused_rows, reference_rows, scratch_bytes_per_worker_limit.
simd_prefill_rows is the subset expanded with SIMD for multi-column use;
shared_prefill_dot_products counts the dots in complete column groups,
not tail columns. Rows are not tokens; a row can serve several columns.

Run test-nexus-weight-only for deterministic comparisons against
ggml's independent decoder and F32 dot on one and four workers, mixed
storage types, multi-column loads, expert selections (including 8 of 256),
masking, scales, invalid IDs and recovery. Synthetic routed tests are not
a whole-Qwen4 inference. For uncached testing use weight-only.py; for
the separate unquantized FP16 route see [FLOAT.md](FLOAT.md).
A speed ratio vs the expanded internal control cannot be attributed
to unmodified low-bit llama.cpp, and CPU data is not a GPU prediction.

Design references: [Roofline](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.html)
for separating arithmetic from data movement; [T-MAC](https://arxiv.org/abs/2407.00088)
for the cost of unpacking. This implementation deliberately does not
use narrow lookup tables or re-quantized activations. Pinned upstream
[decoder](https://github.com/ggml-org/llama.cpp/blob/bbad387cf9a58ed19722e3a14ea7bdf35331f067/ggml/src/ggml-quants.c)
and [CPU vector operations](https://github.com/ggml-org/llama.cpp/blob/bbad387cf9a58ed19722e3a14ea7bdf35331f067/ggml/src/ggml-cpu/vec.cpp)
are the arithmetic references; the actual control runs in the same Nexus
build as the fused path.


## Post-load execution audit

After generating, status.observed_cache reports the type histogram of
attention K/V tensors actually visited by llama_memory_get_tensors.
It does not copy values. Empty caches have no samples; tagged, recurrent or
unknown buffers are counted in other and never re-labelled as K/V. For
this reason the strict measurement script rejects missing ordinary K/V
instead of reporting a requested format as an observation.
For each of weight_usage.dense and .routed, scheduled is the independent
preflight count of nonempty encoded products, entered is the actual number
taken by the strict implementation, and fused_rows plus reference_rows
records the split between the SIMD implementation and FP32 control. A
successfully completed graph with different counts fails. Aborted graphs
can have less work than planned and should be excluded from measurement.
The audit_weights.py driver checks 16 known IDs and the actual dtypes in
a separate process per mode. It is not a new speed sample.
