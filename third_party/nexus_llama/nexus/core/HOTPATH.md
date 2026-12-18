# Native output, verified lookahead and model-specific memory

All features in this document are opt-in. The default CLI remains compatible.
Rebuild all native consumers after updating: `llama_context_params.nexus_top1`
and `llama_model_params.nexus_split_experts` are trailing fields in this fork.
The local JSONL worker and the Python binding communicate across a process
boundary; CPU and Vulkan builds use the same protocol. The driver accepts one
greedy sequence. Nothing here changes the GGUF representation on disk.

## One integer per output row

`--graph-top1` makes the graph produce greedy token IDs. It does not retrieve
an existing answer. The tagged ggml ARGMAX node is separate from the stock
sampler chain. In llama-context the host output reservation and asynchronous
copy are reduced to a token per row; the model still computes vocabulary
logits on the producing backend. The CPU implementation uses SSE2 when
available. The Vulkan shader resolves equal maxima by the lowest token ID
instead of by the lane that happens to win. A first NaN selects index 0 as in
the scalar strict comparator. Other untagged users keep stock semantics.

Use the token API, not raw-logit access with this option. Do not combine with
embeddings, multiple sequences, sampling chains, temperature, penalties,
guidance, an encoder model or --stock-greedy. The worker allows CPU or an
explicit Vulkan backend, not arbitrary GPU kernels with unspecified ties.

- `ready.host_output_bytes_per_row`: payload of the final readback only.
- `status.graph_top1_rows`, `status.graph_top1_gpu_rows`: cumulative counts
  of rows gathered from the reduction backend. Includes prompt evaluation and
  rejected draft rows. Neither is a generated-token counter.
- See `ready.layers`, `ready.buffers` and the Vulkan counters for placement.
  A GPU process with a CPU head is possible. Do not infer bus savings,
  physical RAM or dedicated VRAM from the payload ratio.

## Head placement when the descriptor range is too small

`--vk-tile-head` opts into `ggml_nexus_vk_head_v1` before the logical device
is created. The extension records this worker's fixed maximum number of
logit rows (one plus the verification window, at most 32). Otherwise the
generic weight-support probe tests a synthetic 512 x vocabulary matrix.
That alone can exceed the storage-buffer range even if real requests fit.

For the limited case of contiguous 2-D Q8_0, Q6_K or Q5_K `output.weight`
times F32 activations with no scale and no extra batch dimensions, an input
larger than the descriptor range can use the existing split-M dispatch.
Rows per tile are rounded down to a multiple of 256. At most half a descriptor
of packed weights and no more than one descriptor of FP16 dequantized rows
can be addressed per tile. The resulting row stride remains that of the full
result. A too-small or misaligned geometry is not admitted on this path.
Activation, result, physical allocation and independent Nexus ledger limits
still apply. No new quantization, on-disk slices or extra copy of the head
is required. Other layers and unsupported layouts keep the normal backend
selection. This is not a guarantee of placement; check the report.

`status.vulkan`: `max_storage_buffer_range` in bytes; `head_output_limit`
zero when inactive; `head_tiled_matrices` and `head_tiles` count encoding of
split matmul commands in ggml, not elapsed time or independent queue submits.
On a device with a large enough range there may be no tiling. The functional
fixture that exercised tiling was a Qwen2.5 Q8_0 head on llvmpipe. Qwen4Exp's
Q6_K head and NVIDIA hardware still require device verification.

## Candidate generation and rollback

`--verify-window N` permits up to N extra rows after a real anchor token.
Zero (default) means serial decode. N must be 0..31 and strictly less than
`--ubatch`. `--draft-min M` is the minimum suffix match (2..16, default 4).
A bounded search of the most recent 4096 token IDs **in the current request**
proposes a continuation. No external model or answer cache is consulted.
The target model evaluates all candidate rows in one call. Only a token
matching the target greedy choice is emitted; the first mismatch supplies
the replacement, and all later guesses are discarded. Failed matches back
off. EOS is checked before emission. After a mismatch we synchronize, remove
the invalid sequence suffix and verify the resulting position. If the backend
cannot trim, the worker clears state and replays only the confirmed history.
Hybrid or recurrent use additionally requires the backend to reserve enough
rollback slots. Check `verify_enabled` and `rs_window`. Those slots can cost
substantial memory, especially for GDN. The reference driver supports the
same optional lookup policy so an ablation can expose shared benefits.

Matmul kernels can differ between a single row and a batch. Small numerical
changes may alter a greedy tie or later tokens. This is **not** guaranteed
serial-ID equivalence. Disable the window for strict parity; reject any A/B
timing with different token IDs. A verification window can be slower on
ordinary prose. Do not count verified draft rows twice: only returned,
newly generated IDs count. Per-request counters distinguish batches, proposed,
accepted, rejected and replayed tokens, forward calls and evaluated rows.
Replay time is charged to elapsed decode time, not to the forward-call count.

## Lossless checkpoint history

`--snapshots-mib N --snapshot-codec delta --slots 8 --stride 32
--checkpoint-decode` records checkpoints during prefill and generation.
Use `cache:false, reuse:true` and an initial `reset:true` to benchmark a
fresh history. A nonzero verification window conflicts with decode checkpoints.
The raw format stays the default. Slots are capped at 64 raw or 8192 delta.
Zero budget disables checkpoints. The quota counts retained payloads, not the
whole process. Scratch buffers, input IDs, model, KV, GPU and allocator
overhead must not be confused with the memory saved by sharing older cuts.

Delta keeps the latest state in full, stores changed tails, and reconstructs
older cuts using verified common serialized prefixes and metadata. Exact
prefix equality is required. Invalid structure, unsupported layouts or broken
lineage can drop an old history and start a fresh base. Incompatible state,
failed integrity verification or insufficient space can trigger a cold
replay. No data are written to disk. XXH3 is an integrity check, not an
authentication boundary. It uses the repository's existing xxHash vendor code.

`{"op":"audit_snapshots","timeout_ms":1200000}` reconstructs and checks
each retained image for delta; compare verified count and bytes to
`snapshots` and `snapshot_full_raw_bytes`. The latter sums logical serialized
state lengths for either codec. Divide by `snapshot_bytes` only for the same
verified history with at least two retained cuts. The latest full base
is included; `snapshot_last_logical_increment` is NOT a self-contained
encoding. `checkpoint_spare_buffer_bytes`, audit `scratch_bytes` and worker
peak reported separately. Compare raw and delta only at the same coverage.
For hybrid Qwen4Exp the recurrent tail may dominate; verify rather than infer
a ratio from a small transformer fixture.
