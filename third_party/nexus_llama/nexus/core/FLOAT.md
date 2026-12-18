# FP16 weights, native F32 activations and F32 KV

Pass --float-only to the CPU worker (or NativeConfig.for_model(...,
float_only=True)) to reject an incompatible input before inference. This
is a strict opt-in contract, not a way to restore missing bits from an old
Q-file. A manual CLI invocation with this switch also runs metadata
validation. It defaults K and V to F32. An explicit different type fails
closed. The native Python dataclass constructor requires both F32 fields
when the flag is true; the for_model and NexusSession.auto helpers set
them for you.

## Admission

* Inspect every tensor type, not the name or general.file_type hint.
  Only F32 and F16 tensor payloads pass. No q*, iq*, fp8 or other types.
  Split, truncated, noncausal and auxiliary files remain subject to the
  standard dispatcher restrictions. A metadata-only diagnostic may
  report incomplete data, but inference still refuses it.
* Dense, non-recurrent CPU models only. The strict route never sends
  unsupported input to a low-bit or GPU fallback. Check source provenance:
  a user who has already widened rounded weights into an F16 container
  cannot be detected from the payload alone. Use original releases.
* BF16 is a floating storage format; it is not pronounced integer-
  quantized. The pinned CPU backend's default BF16 dot converts incoming
  F32 activations to BF16. Such files are intentionally outside this
  strict route, as are MoE/stateful and accelerator paths not checked here.
* K/V are F32, flash attention is disabled on both sides of the comparison
  to avoid the F32-to-F16 cast in that implementation. The new GEMV path
  never narrows FP32 activations. It does not create weight packs, LUTs,
  low-bit inputs, approximate sums or sparse pruning. The optional prefix
  codec preserves serialized bytes; disable it for fresh-speed tests.
* Compatibility mode without this flag still accepts previously supported
  low-bit checkpoints. Its results are not float-only evidence.

## Kernel

The built-in ggml CPU kernel already widens F16 weights to F32 and
operates on F32 vectors. Nexus shares each vector read among four rows on
AVX-512, two on AVX2+F16C+FMA. It preserves all four accumulator chains
and the native reduction tree **for that ISA**, writes each final row
directly to the output, and divides a matrix into dynamic groups of 16
or 32 rows. The prefetch option requests the next group of 4/2 rows from
the same assigned tile and never reaches past a row. Hints are not
guaranteed to populate any particular hardware cache. There is no
persistent packed matrix, quantized scratch, extra K/V or grouped
sequence. The normal worker barrier remains. Very narrow or misaligned
widths, wide outputs without an eligible layout, scaled or batched ops,
prefill and unsupported ISAs stay on the backend path. An incomplete
final row group is handled by the original scalar-row dot.

Flags: --fp-lane auto|stock|fused|prefetch. The last two select the shared
activation path without/with processor cache hints. Auto picks prefetch on
recognized optimized CPU families with eligible F16 weights and the right
compiled kernel. Diagnosis reports f16_matrices (potential), fp_rows_per_tile
and fp_lane. status.fp_lane_calls is the actual number of operators,
including any other one-column graph such as the final prefill column.
It is not a token counter. On an unvalidated host compare stock before
deciding which path to retain. The --float-only contract also admits F32
weights on the backend's ordinary float path; they are not silently
converted or counted as fused.

## Instrumentation

--profile-cpu adds status.cpu_profile.decode. Trace installation happens
at synchronized boundaries, after prefill for each request. It is
cumulative for a session. Two alternating slots per worker hold the
start and finish of consecutive single-vector MUL_MAT ops. Each op's
wall_us is max(finish)-min(start), one interval, not a sum over cores.
finish_spread_us sums max(finish)-min(finish). Ties in last_count are
credited to the first worker. The private lane counters include assigned
rows, claims and time waiting for the slowest body. Node-end barriers are
not part of body time. Internal synchronization is included. The graph
timer brackets the first thread's entry and the last one's finish before
the graph-end barrier. Sampled limits and runtime overhead can affect
the observations. Logical tensor bytes are not measured DRAM traffic.

A separate ABI-registered procedure keeps the v1 CPU profile layout intact.
Trace memory (~65 KiB) is allocated only when requested. New speed reports
use no tracing; do not score instrumented timings. Run test-nexus-float
to check every result bit on synthetic full matrices, including tails,
fallthroughs and replay on a private pool. The comparison driver requires
identical prompt, generated IDs and finish reason on one ISA. Cross-ISA
arithmetic and output equivalence are not assumed.

## Design references

* [Goto & van de Geijn, Anatomy of High-Performance Matrix Multiplication](https://www.cs.utexas.edu/~pingali/CS378/2008sp/papers/gotoPaper.pdf):
  keep reusable operands in registers, control the next reads. Adapted
  here for a matrix-vector decode without repacking the entire matrix.
* [Williams, Waterman & Patterson, Roofline](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.html):
  account for the bytes as well as FLOPs. The trace supplies logical
  weights per graph, not a measured physical bandwidth ceiling.
* [Wei et al., T-MAC](https://arxiv.org/abs/2407.00088) is a low-bit
  inference technique. Its LUT arithmetic was **not** used on FP16.
* [Pinned upstream F16/F32 reference](https://github.com/ggml-org/llama.cpp/blob/bbad387cf9a58ed19722e3a14ea7bdf35331f067/ggml/src/ggml-cpu/vec.cpp):
  preserve ggml_vec_dot_f16_f32's accumulator order for each ISA.
