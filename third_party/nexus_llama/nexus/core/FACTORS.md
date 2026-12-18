# Exact coefficient factors (CPU, original GGUF)

**Admission:** use --keep-weights. This changes neither the file nor the
encoding of any tensor. The additional matrix-product logic is strictly
on the existing F32 input path. It operates inside both MUL_MAT and
MUL_MAT_ID. --weight-only reference keeps the independent GGML to_float
and F32 dot for testing. A missing ISA uses that control, not a new low
precision path. See WEIGHT_ONLY.md for accepted types and bounds.

## Default selection

The 32-element AVX2 F32 reduction uses the preceding TILES single-column
kernel by default. This includes expert-routed columns. The factor
rectangle is enabled for eligible dense matrix prompts. The AVX-512
64-element path uses factor decode. Check status.weight_usage.matrix_factors.single_column
for the actual selection (tiles or factor), not the GPU or model name.
Use build.py --cpu --factor-decode to opt into factor decode on AVX2, or
configure CMake with -DNEXUS_FACTOR_DECODE=ON. The build script puts this
variant in a separate *-factor directory. Neither option enables integer
activations. The block counters count dense SIMD *input blocks* independent
of kernel choice; do not credit single-column coefficient savings to the
conservative AVX2 variant.

## What is factored

For one 256-weight Q5_K block, view the codes as eight rows of 32:

    Q[g,j] = low4[g,j] + 16 * high1[g,j]
    C[g,:] = (d * scale[g], -dmin * minimum[g])
    W = diag(C[:,0]) * Q + C[:,1] * ones(1,32)

For Q6_K, sixteen rows of 16, retain the signed codes:

    Q[g,j] = low4[g,j] + 16 * high2[g,j] - 32
    W = diag(d * signed_scale) * Q

These small matrices are conceptual, never reserialized. A fixed sequence
of masks and word shifts reconstructs each original 5/6-bit value. Bits
selected by the mask cannot cross byte lanes. Four coefficient entries
are expanded together, then shuffled directly to consumers. This replaces
16 scalar coefficient extractions/conversions with four groups of four in
the source, not a guaranteed fourfold reduction in machine instructions.
There are still 16 mathematical coefficient products per block. The
Q6_K zero-bias path uses a multiply rather than a multiply-add with +0;
it skips the redundant addition in source, not a measured reduction in
FPU cycles. Coefficients and weights use the original F32 expansion.
Half scales have at most 11 significant bits. Multiplying by the small
integer factors fits the 24-bit precision of binary32 for finite stored
scales; the affine subtraction is rounded before multiplying by X.

**Do not pull C through the dot product.** In real arithmetic it would be
legal to use alpha * dot(Q,X) + beta * sum(X). With F32, the intermediate
rounding points differ and so do the last bits. The optional
nexus-factor-check reads selected original GGUF rows and reports the
observed discrepancy for a controlled *scalar group* reduction. A
constructed adjacent-F32 competitor demonstrates a possible order
reversal; it is not an observed network logit or an answer change.
No approximate low rank, pruning, extra quantization or alternative
summation order is enabled. The native dot preserves the four chains of
the corresponding ISA. Bitwise equivalence is tested within one ISA, not
promised for all CPUs or all networks.

## Rectangular prefill

In dense Y = W X, a complete output rectangle shares both W and X vectors.
On x86 AVX-512, two rows by three columns run in 24 accumulator registers.
For K <= 8192 the pair fits the old 16,384-float (64 KiB) per-worker
scratch. The last unpaired row, K > 8192 or fewer than three columns
retain the previous 1x4 path. AVX2 uses a 1x3 rectangle and 12 chains.
Short tails use 1x2 or a single unpadded F32 dot. No whole-model transposed
copy, persistent weight cache, activation transform or cross-row reduction.
Routed products still touch only selected experts, do not combine IDs
across tokens and do not enter the dense rectangle. A separate single
column function prevents the compiler from spilling decode state into
a large frame when the prefill microkernel is present.

The old stats ABI is unchanged. The optional ggml_nexus_factor_v1 callback
registers 88 bytes of counters for a private worker. Read
status.weight_usage.matrix_factors only after successfully completed
requests. The counters cover dense SIMD weight products, not routed,
fallback, attention, the full runtime or the allocator. Logical prefill
operand bytes count reads **requested by the rectangle algorithm**, not
DRAM transactions, RSS, file size, GPU RAM, energy, or instructions. They
exclude the common cost of decoding the GGUF rows into scratch, writes,
and weights used in single-column decode. The old and current counts are
computed on *the same incoming shapes*. For M rows, K channels, N > 1 input
columns and S slices, in floats per element of a row:

    old:       X = N,           W = floor(N/P) + N mod P, P=4 or 2
    new 2x3:   X = N - 1.5 * floor(N/3), W = ceil(N/3)
    new 1x3:   X = N,                     W = ceil(N/3)

Count per eligible row, multiply by K * S * 4 bytes, sum and include any
legacy rows. More reads of W can be traded for fewer of X. Dense block
counts cover the original encoded weight blocks read in both phases,
not a new storage format. The separate profiling run can check these
against logical weight bytes divided by 176 and 210 for Q5_K and Q6_K.

## Verification

* test-nexus-weight-only: exact mixed dense and expert matrix products,
  controls, -1 masks, refusals and recovery.
* test-nexus-factor: F32 bytes, duplicated rows across job boundaries,
  zero and finite extreme half scales, K=8192/8448/16384 and column tails.
* compare-blocks.py loads the same standalone executable against both
  shared libraries in ABBA order. It reads original weights and synthetic
  F32 inputs; its timings are microseconds per matrix, not tokens/s.
* compare-factor.py compares full fresh answers from the uploaded TILES
  worker and this worker. --profile is a separate unscored diagnostic.
  audit_weights.py cross-checks the first 16 IDs using the independent
  GGML expansion + F32 dot on the same machine and argument set.
* check-hybrid.py is a functional synthetic MoE test using the pinned
  Qwen4Exp vocabulary. Do not equate it with the original 35B payload.
  GPU admission remains closed in this strict mode; see TILES.md.
