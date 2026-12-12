# Nexus integration contracts

**[nexus-engine: native worker, Vulkan control and protocol](core/README.md)**.
The resident worker does not need a server. Seven tests with the core enabled;
the four legacy tests and separate HTTP path are described below.

Build from the llama.cpp root with LLAMA_NEXUS, NEXUS_BUILD_TESTS,
LLAMA_NEXUS_SIMPLE_BINDINGS and LLAMA_BUILD_SERVER enabled. Run
ctest --test-dir BUILD_DIR -C Release -R nexus- --output-on-failure after
building the four test-nexus-* targets. Run benchmark_nexus_integration against
an already running server: benchmark_nexus_integration http://127.0.0.1:8080 local-model.

Placement uses integer byte charges for registered layers, not a model-size
heuristic. Reassignment releases the previous charge only after the new
assignment fits. For Qwen4Exp on one GPU with --nexus-vram MIB, reserve the
output head and choose a contiguous tail of active trunk blocks; an inactive
MTP block is skipped. Large PLE inputs are not treated as recurrent weights.
Use --load-mode mmap --lazy-mode on --fit off -ngl all. The new planner reports
eligible weight bytes only. Driver allocations, KV, activations, workspaces,
CPU mapping and backend fallbacks are separate. A callback can narrow the
selection but cannot override the cap. NVMe is a planner tier, not a new disk
kernel; the integration passes non-GPU placements to CPU/mmap.

test-nexus-qwen-tail uses the target GGUF's real tensor sizes and 65 budgets.
The 12288 MiB example fits blocks 20..39 and the vocabulary head (no MTP).
This is a deterministic calculation, not measured speed or VRAM. Observe the
actual device via the matching nexus-simple verify_rewrite command.

The standalone nexus_kv_cache API handles FP32, scaled E4M3FN, BF16 and INT8.
Its layout is [batch, sequence, head, channel]; size includes both K and V and
per-batch scales. It is not a replacement for ggml's inference KV allocator.
Use one placement context per loading model; nexus_integration_bind borrows a
context. Legacy convenience handles are thread-local.

Rebuild C clients. The C ABI uses C++17 and existing vendored HTTP and JSON
libraries. The memory API provides bounded in-memory text storage by namespace,
not a persistent vector database. Vector retrieval expects caller embeddings.
Generation uses a real OpenAI-compatible chat completions endpoint; missing
usage is not inferred from requested length. Quality is NaN when unmeasured.
