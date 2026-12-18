# Nexus Simple 0.0.1-alpha — recorded result

## Integrated run

- **Memory and orchestration:** `NexusEngine`
- **Compressed Nexus core:** BPCN loaded from a 2-bit RNC archive
- **Generation backend:** local `llama-server` with `Qwen3-8B-Q4_K_M.gguf`
- **GPU:** NVIDIA GeForce RTX 4060 Ti 16GB
- **RNC archive:** 83,350 bytes; 28.94× smaller than the dense FP32 tensor payload
- **Retrieved record:** `Test reactor asset code is AURORA-731; its current status is GREEN.`
- **Question:** `What are the exact code and status of the test reactor?`
- **Qwen answer:** `The exact code of the test reactor is AURORA-731, and its status is GREEN.`
- **Prompt/completion:** 109 / 23 tokens
- **Measured retrieval/model request:** 3.83 ms / 1.77 s

The 28.94× measurement compares the serialized RNC archive with the core's dense tensor payload. The current loader expands the core back to dense FP32 tensors before BPCN execution, so this is not a runtime RAM saving. It is also not a measurement of Qwen weight compression or Qwen GPU memory.

## Reproduce the setup

Start a local OpenAI-compatible Qwen server, then point the unified engine to it and enable the RNC core:

```python
from nexus_simple import NexusEngine

NexusEngine.compress_core("./core-2bit.zip", seed=11, bits=2)

with NexusEngine(
    save_dir="./alpha-run-memory",
    embed_provider="hash_offline",
    bpcn_compressed_path="./core-2bit.zip",
    llm_url="http://127.0.0.1:8095/v1/chat/completions",
    llm_model="Qwen3-8B-Q4_K_M",
    llm_ctx_tokens=2048,
    llm_max_tokens=96,
    disable_thinking=True,
) as nexus:
    nexus.memory.ingest(
        "Test reactor asset code is AURORA-731; its current status is GREEN."
    )
    print(nexus.ask(
        "What are the exact code and status of the test reactor?",
        model="local",
    ))
```

## Scope

This is one real end-to-end retrieval and generation result, not a statistically broad model-quality benchmark. The alpha was developed by one person over two weeks. It demonstrates Nexus retrieval working with the RNC-compressed BPCN core and a local Qwen backend.
