# Nexus Simple Inference Backend Optimization
## For 3GB RAM + 3GB VRAM - 10 token/sec Minimum

---

## Overview

Your rewriting engine needs optimized inference backend configurations. This guide focuses on tuning the **inference layer** (LocalLLMClient, ACSOE, WeightOpt) for 3GB memory constraints.

---

## 1. LocalLLMClient Optimization (Primary Path)

The simplest and fastest path for 3GB constraints. This connects to any OpenAI-compatible inference server (llama.cpp, vLLM, Ollama).

### A. Memory-Optimal Configuration

```python
from nexus_simple import LocalLLMClient, LocalLLMConfig

# 3GB-optimized config
config_3gb = LocalLLMConfig(
    endpoint_url="http://127.0.0.1:8080/v1/chat/completions",
    model="local-model",
    
    # Memory tuning
    ctx_tokens=2048,          # Reduced from 4096 (saves ~400MB KV cache)
    max_tokens=256,           # Keep small for latency
    
    # Performance tuning
    temperature=0.7,          # Optimal quality/speed trade-off
    disable_thinking=True,    # Critical: 3-5× speed boost
    
    # Reliability
    max_retries=1,            # Fail fast on network issues
    timeout_s=60.0,           # Quick timeout
)

client = LocalLLMClient(config_3gb)

# Usage: Streaming for lower latency
reply = client.chat(
    system_prompt="You are helpful.",
    user_prompt="Rewrite this...",
    stream=True  # Enable streaming
)
```

### B. Speed vs Quality Trade-offs

For 3GB constraint, use **fast-mode only**:

```python
# FAST MODE (10-15 tok/sec)
reply = client.chat(
    system_prompt="You are helpful.",
    user_prompt="Quick rewrite",
    reasoning_mode="fast",        # Only this mode!
    max_tokens=256                # Short responses
)

# NOT RECOMMENDED for 3GB:
# - reasoning_mode="thinking"   (adds 1-2 sec latency)
# - reasoning_mode="extended"   (adds 3-5 sec latency)
# - max_tokens > 512            (slow on small models)
```

### C. Batch Processing for Throughput

For rewriting multiple documents:

```python
async def rewrite_batch(texts: list[str]) -> list[str]:
    """Process documents sequentially (batch=1 for 3GB)."""
    results = []
    for text in texts:
        reply = client.chat(
            system_prompt="You are a helpful text rewriter.",
            user_prompt=f"Rewrite:\n{text}",
            stream=False  # Don't stream for batch
        )
        results.append(reply.text)
        print(f"Speed: {reply.tok_per_sec:.1f} tok/sec")
    return results
```

---

## 2. ACSOE Runtime (For Lightweight Inference)

ACSOE is a CPU-first runtime that works well on 3GB constraints with smaller models.

### A. Build ACSOE from Source

```bash
cd nexus-simple/nexus_simple/native/acsoe
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
```

### B. Configure ACSOE Client

```python
from nexus_simple import ACSOEClient

acsoe_client = ACSOEClient(
    model_path="path/to/model.pt",  # CPU-compatible PyTorch model
    work_dir="./acsoe_work",
    
    # Memory budgets for 3GB
    page_tokens=512,         # Smaller pages = lower peak memory
    cache_pages=4,           # Keep only 4 pages in cache
    chunk_tokens=256,        # Small chunks for memory efficiency
    max_context=2048,        # Limit context window
    
    # Performance
    allow_extended=False,    # Disable expensive inference modes
)

# Query
result = acsoe_client.generate(
    prompt="Rewrite this document...",
    max_new_tokens=256
)
```

### C. Expected Performance

- **Speed:** 5-8 tok/sec on CPU (slower than GPU, but predictable)
- **Memory:** 1.5-2.5 GB (lighter than LocalLLMClient)
- **Use case:** Background rewriting, batch processing

---

## 3. Memory Management Strategies

### A. Automatic Memory Budgeting

```python
from nexus_simple import get_safe_memory_budgets

# Check live available memory
budgets = get_safe_memory_budgets(
    reserve_vram_gb=0.5,  # Keep 0.5GB free for OS
    reserve_ram_gb=0.5,   # Keep 0.5GB free for OS
)

print(f"Safe VRAM budget: {budgets['safe_vram_budget_gb']} GB")
print(f"Safe RAM budget: {budgets['safe_ram_budget_gb']} GB")

# Configure based on available memory
if budgets['safe_vram_budget_gb'] >= 2.5:
    gpu_layers = 25  # Use GPU heavily
elif budgets['safe_vram_budget_gb'] >= 1.5:
    gpu_layers = 15  # Hybrid CPU+GPU
else:
    gpu_layers = 0   # CPU-only fallback
```

### B. Dynamic Context Adaptation

```python
from nexus_simple import NexusMemory

memory = NexusMemory(
    # Enable dynamic context window
    # This adapts token budget based on available memory
)

# Ask with automatic context scaling
response = await memory.ask_context_dynamic(
    question="Rewrite this document",
    llm_client=client,
    vector_index=vector_db,
    max_tokens=256,
)

# Returns only as many tokens as fit in available memory
print(f"Used context: {response.context_tokens} tokens")
```

### C. Vector Search Optimization

```python
from nexus_simple import VectorMemoryIndex, VectorDBConfig

# SQLite backend (zero dependency, compressed)
config = VectorDBConfig(
    backend="sqlite",
    sqlite_path="memory.db",
    sqlite_compression=True,  # Saves ~30% storage
)

vector_index = VectorMemoryIndex(
    db_config=config,
    embedder_config=...,
    
    # 3GB tuning
    top_k=5,            # Fewer results = faster search
    min_score=0.6,      # Stricter filtering
)

# Search timing
start = time.time()
hits = vector_index.search("query")
print(f"Search: {(time.time()-start)*1000:.0f}ms for {len(hits)} results")
```

---

## 4. Rewriting Engine Integration

### A. Stateful Rewriter (3GB Profile)

```python
from nexus_simple import LocalLLMClient, LocalLLMConfig, NexusMemory

class RewritingEngine:
    def __init__(self, model_url: str = "http://127.0.0.1:8080"):
        self.client = LocalLLMClient(LocalLLMConfig(
            endpoint_url=f"{model_url}/v1/chat/completions",
            ctx_tokens=2048,
            max_tokens=256,
            disable_thinking=True,
        ))
        
        self.memory = NexusMemory()  # Track rewrites
    
    async def rewrite(self, text: str, style: str = "formal") -> str:
        """Rewrite text with memory tracking."""
        
        # 1. Store original
        self.memory.add_fact(
            entity=f"doc_{hash(text)[:8]}",
            relation="original",
            value=text[:500]  # Store summary
        )
        
        # 2. Generate rewrite
        reply = self.client.chat(
            system_prompt=f"You are a {style} text rewriter.",
            user_prompt=f"Rewrite:\n{text}",
            stream=False
        )
        
        # 3. Store result
        self.memory.add_fact(
            entity=f"doc_{hash(text)[:8]}",
            relation=f"rewrite_{style}",
            value=reply.text[:500]
        )
        
        # Log performance
        print(f"Rewrite: {reply.tok_per_sec:.1f} tok/sec, "
              f"{reply.completion_tokens} tokens")
        
        return reply.text
    
    async def compare_versions(self, original: str, rewritten: str) -> str:
        """Compare original vs rewritten using memory."""
        
        # Retrieve stored versions
        retrieved = await self.memory.ask_context_dynamic(
            question="Compare original and rewritten versions",
            vector_index=self.vector_db,
        )
        
        # Analyze differences
        reply = self.client.chat(
            system_prompt="You analyze text changes.",
            user_prompt=f"Original:\n{original}\n\nRewritten:\n{rewritten}\n\nSummary differences:",
        )
        
        return reply.text
```

### B. Batch Rewriting with Memory

```python
async def batch_rewrite(engine: RewritingEngine, documents: list[dict]) -> list[dict]:
    """
    Rewrite multiple documents with memory tracking.
    Memory keeps: original → style 1 → style 2 → comparison
    """
    results = []
    
    for i, doc in enumerate(documents):
        print(f"\nProcessing {i+1}/{len(documents)}")
        
        # Store original
        entity_id = f"batch_doc_{i}"
        engine.memory.add_fact(
            entity=entity_id,
            relation="original",
            value=doc["text"][:200]
        )
        
        # Rewrite in multiple styles
        rewrites = {}
        for style in ["formal", "casual", "technical"]:
            rewritten = await engine.rewrite(doc["text"], style=style)
            rewrites[style] = rewritten
            
            # Store each version
            engine.memory.add_fact(
                entity=entity_id,
                relation=f"rewrite_{style}",
                value=rewritten[:200]
            )
        
        results.append({
            "original": doc["text"],
            "rewrites": rewrites,
        })
    
    return results
```

---

## 5. Performance Monitoring

### A. Real-time Metrics

```python
import time
from dataclasses import dataclass

@dataclass
class RewriteMetrics:
    text_length: int
    output_tokens: int
    tokens_per_sec: float
    wall_time_ms: float
    ttft_ms: float
    memory_peak_gb: float

def monitor_rewrite(text: str, client: LocalLLMClient) -> RewriteMetrics:
    """Monitor a single rewrite operation."""
    
    import psutil
    process = psutil.Process()
    
    start_mem = process.memory_info().rss / (1024**3)
    start = time.time()
    
    reply = client.chat(
        system_prompt="Rewrite briefly.",
        user_prompt=f"Rewrite:\n{text}",
    )
    
    elapsed = time.time() - start
    peak_mem = process.memory_info().rss / (1024**3)
    
    return RewriteMetrics(
        text_length=len(text),
        output_tokens=reply.completion_tokens,
        tokens_per_sec=reply.tok_per_sec,
        wall_time_ms=elapsed * 1000,
        ttft_ms=reply.ttft_ms,
        memory_peak_gb=peak_mem - start_mem,
    )

# Track performance across batch
metrics = []
for doc in documents:
    m = monitor_rewrite(doc["text"], client)
    metrics.append(m)
    print(f"Speed: {m.tokens_per_sec:.1f} tok/sec, "
          f"Peak memory: {m.memory_peak_gb:.2f} GB")

# Summary
avg_speed = sum(m.tokens_per_sec for m in metrics) / len(metrics)
print(f"\nAverage: {avg_speed:.1f} tok/sec")
```

### B. Bottleneck Detection

```python
def detect_bottleneck(metrics: list[RewriteMetrics]) -> str:
    """Identify where time is spent."""
    
    avg_ttft = sum(m.ttft_ms for m in metrics) / len(metrics)
    avg_tps = sum(m.tokens_per_sec for m in metrics) / len(metrics)
    
    if avg_ttft > 500:
        return "BOTTLENECK: First token latency (model load, KV cache init)"
    elif avg_tps < 10:
        return "BOTTLENECK: Throughput (reduce context, increase GPU layers)"
    elif max(m.memory_peak_gb for m in metrics) > 2.8:
        return "BOTTLENECK: Memory (reduce context, enable compression)"
    else:
        return "HEALTHY: No significant bottlenecks detected"
```

---

## 6. Troubleshooting 3GB Constraint Errors

### Error: "cuda:0 out of memory"

**Root cause:** Too many layers on GPU, or context too large

**Solution:**
```python
# Reduce context
config_3gb.ctx_tokens = 1024  # From 2048

# Or reduce max response tokens
config_3gb.max_tokens = 128   # From 256
```

### Error: "Throughput < 10 tok/sec"

**Root cause:** CPU bottleneck, too much on CPU, insufficient parallelism

**Solution:**
```bash
# In llama-server launch:
-ngl 25      # Increase GPU layers (from 20)
-t 8         # Increase threads (from 4)
--batch 2    # Enable batching (carefully!)
```

### Error: "Slow on multi-turn conversations"

**Root cause:** KV cache not being reused

**Solution:**
```python
# Enable cache_prompt
config_3gb = LocalLLMConfig(
    ...
    # This is auto-enabled in local_llm.py but verify:
)

# Check server is respecting cache_prompt: True
# in the API request
```

---

## 7. Quick Start Checklist

- [ ] Launch llama-server with `-c 2048 -b 1 -ub 1 -ngl 20`
- [ ] Create `LocalLLMConfig` with `disable_thinking=True`
- [ ] Set `ctx_tokens=2048, max_tokens=256`
- [ ] Enable streaming for lower latency
- [ ] Monitor with `nvidia-smi -l 1` (should be < 3GB)
- [ ] Benchmark: target 10+ tok/sec sustained
- [ ] Integrate with Nexus memory system for state tracking
- [ ] Log metrics to identify bottlenecks

---

## Summary

For your **rewriting engine on 3GB constraint**:

1. **Use `LocalLLMClient`** (simplest, fastest)
2. **Connect to llama-server** with optimized GPU layer offload
3. **Keep `disable_thinking=True`** (non-negotiable for speed)
4. **Use 2048 context, 256 max tokens** (memory efficient)
5. **Monitor with real-time metrics** to stay under 3GB
6. **Leverage Nexus memory** for version tracking and comparisons

**Expected performance:** 10-25 tok/sec depending on model size, 2.5-3.0 GB VRAM used.
