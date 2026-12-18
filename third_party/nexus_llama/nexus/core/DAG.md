# Exact grouped prefill and dense activation sharing

Use `--keep-weights` (strict CPU). See [FACTORS.md](FACTORS.md) and
[WEIGHT_ONLY.md](WEIGHT_ONLY.md) for admission, original codes, the independent
GGML to_float + F32-dot control and the conservative AVX2 single-column path.
This release adds no model pass, integer activations, repacking, new weight
encoding, pruning, approximate cache hit, or lower-precision KV. No GPU path
is enabled by these changes.

## 1. Sparse block schedule at the actual MoE operator

For selected slots i=(token,rank), the old CPU implementation computed
Y_i = W[e_i] X_i independently. A slot may be masked (-1); otherwise e_i is
the router's actual decision. Before a strict SIMD MUL_MAT_ID with multiple
tokens, worker 0 stably counting-sorts the **ordinals** i into expert buckets
in the existing graph workspace. It does not gather or concatenate X.
A job owns a disjoint 16-row output band of one expert and a list of up to
64 destination columns. All workers see this immutable plan at the existing
node barrier. The original shared chunk counter distributes jobs dynamically.

For each non-singleton job the worker expands the encoded row once to the
same private F32 scratch it already owns. The worker directly reads the
appropriate strided F32 columns and writes the independent Y_i back to
their original destinations. Equivalently, with a slot permutation P this
evaluates per-expert diagonal blocks and applies the inverse permutation to
the output locations, not to the arithmetic of a dot product. A single
expert column continues to use the original direct streaming dot. An
all-unique map takes the original operator, not a padded grouped invocation.
Masks write zero directly; out-of-range IDs still fail in the strict path.
The per-expert/channel post-scales and the subsequent router reduction are
not moved or reassociated. A bucket longer than 64 splits (65 -> 63 + 2);
the accounting includes every split, not merely distinct experts.

Complexity of planning for S selected slots, E experts and max block width L:
O(S + E + 3L), bounded by S <= 1024, E <= 512, L <= 64. The plan borrows
8,600 bytes in this build from GGML operation scratch and requires no new
heap allocation per operation. Too little or misaligned scratch, unsupported
types, a single input token, non-SIMD K tails and oversized maps use the
prior strict path. Original weight-operand admission still applies.
Per worker: up to two arrays of 64 pointers (1,024 bytes on x64) in addition
to the existing 64 KiB row scratch and ordinary frame/register spills.
An optional 144-byte counter block belongs to the worker pool, not each
matrix. Retained model buffers are unchanged.

## 2. Bounded shortest path for each width

Vertices 0..L denote the number of columns done. An edge of width w in
{1,2,3} appends one exact kernel. For R rows a width-one tail needs 2R
K-vector operands; a wider rectangle needs w activations and R weights.
Take R=2 on the 64-element AVX-512 path when two rows fit (K<=8192), one
otherwise. The last odd row uses the same optimal decomposition. Minimize
the tuple (logical vector operands, number of singleton residues):

    D[0] = (0,0)
    D[j] = min_lex over 1 <= w <= min(3,j):
            D[j-w] + (w == 1 ? 2*R : w+R, w == 1)

The last edge of every optimum has one of those three widths; removing it
leaves an optimal prefix. Storing the final widths for 0..L permits bounded
backtracking in each job, with a wider final edge on equal tuples. For
R=2, four columns choose 2+2 (8 operands) over 3+1 (9); seven choose
3+2+2. The recurrence is evaluated once per admitted matrix, never per
weight. With this fixed kernel menu the optimum for j>=2 also has the
closed-form cost j + R ceil(j/3), with no singleton. test-nexus-dag
checks the DP against complete enumeration for j<=16 and this identity for
2..64, for both row counts. This is a minimum **in this restricted cost
model**, not a global memory-placement, cache-miss or latency optimum.
Grouping is the reason for the large reduction in repeated expansions;
the measurements do not attribute that entire gain to the DP itself.

The four FMA chains, K traversal and final reduction of each output are
unchanged. No scaling factor crosses a sum or an FMA. The algorithm
reduces expansion and operand reads, not the mathematical number of
weight-by-activation products. It cannot accelerate an inherently serial
new-token loop by grouping future tokens that do not yet exist.

## 3. Dense single-column stream

Only for a 64-element AVX-512 SIMD step, K divisible by 64 and original
Q5_1 or Q8_0 weights, the dense one-column path uses a shared activation
load for two adjacent rows, each retaining its own four F32 chains. The
odd row, every routed single-token operation, all Q5_K and Q6_K decode
and conservative AVX2 release path keep the previous algorithm. Q8_0
here is an existing **weight** type, not a conversion of the input.
This targets the measured Qwen2.5 control, not a claim about the full
Qwen4Exp model, whose activated bytes are largely Q5_K and Q6_K.

## Diagnostics

- `status.weight_usage.route_dag` is absent/null without the active
  versioned backend. Attempts include rejected plans, planned counts only
  admitted matrices. previous/current slots, encoded bytes, and weight
  elements count the same scheduled nonmasked inputs versus expansions
  after grouping **only within admitted operators**. shared_widths is
  a histogram of width 1/2/3 edges per group, not per output row.
- `planning_us` includes the planner and its bookkeeping on worker 0,
  not the whole operation. All normal timings include the cost.
- `paired_decode_rows` and `shared_input_bytes` count dense single-column
  rows and logical F32 input reads avoided. They are NOT physical traffic,
  saved RAM, or a decrease in model size.
- `test-nexus-dag` includes non-contiguous route maps, 1024 slots, masks,
  long runs, a 256-expert selection, K=8448, per-expert/per-channel scales,
  graph rejection/recovery and bit comparisons with the independent
  to_float + F32-dot path on one and four workers. SIMD graph tests skip
  explicitly if the build has only a reference path.
- The release's ordinary --profile-cpu trace covers dense operations, not
  selected experts. The separate optional route-only.patch is a measurement
  aid for disposable copies of both trees. It redirects the trace to
  MUL_MAT_ID prefill only. Never apply it to a scored or deployed binary.
  The supplied route-spans.py takes a previously matched 64-token report,
  checks first IDs and actual F32 KV, evaluates one new ID per prompt, and
  sums independent per-node max(worker end)-min(worker start) intervals,
  including the planner, within-node synchronization and scales. Its
  measurements are not token/s or a sum of core times. See START-RU.txt.

## Design reading (adaptations, not borrowed implementations)

- [MegaBlocks, MLSys 2023](https://proceedings.mlsys.org/paper_files/paper/2023/hash/5a54f79333768effe7e8927bcccffe40-Abstract-mlsys2023.html):
  sparse expert grouping without dropping tokens. Our operator is CPU inference.
- [CUTLASS grouped scheduler](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/grouped_scheduler.html):
  distribute tiles across problems of unequal sizes.
- [FlashInfer, MLSys 2025](https://proceedings.mlsys.org/paper_files/paper/2025/hash/dbf02b21d77409a2db30e56866a8ab3a-Abstract-Conference.html):
  separate planning from execution for dynamic shapes.
- [AutoGraph, AAAI 2023](https://ojs.aaai.org/index.php/AAAI/article/download/26343/26115):
  constrained schedule choices with DP. The state and recurrence above
  are specific to this CPU reduction, not that GPU optimizer.
- [T-MAC, revised 2025](https://arxiv.org/abs/2407.00088):
  trade repeated low-bit expansion against reusable work. No LUT
  requantization or paper speedup is imported into this implementation.
