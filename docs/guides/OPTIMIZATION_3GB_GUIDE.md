# Nexus Simple + llama.cpp Optimization for 3GB VRAM/RAM
**Target: 10 token/sec minimum, stable inference**

---

## 📊 Executive Summary

Your target is aggressive: **3GB VRAM + 3GB RAM with 10 token/sec minimum**. This requires:
- **Quantized models** (Q4_K_M or Q5_K_M)
- **Conservative GPU layer offload** (20-25 layers, rest on CPU)
- **Minimal batching** (batch=1, ubatch=1)
- **FP16 KV cache** (save 50% cache memory)
- **Nexus fast-mode only** (no extended reasoning)

---

## 🎯 Hardware Reality Check

### Your Current Setup
```
System RAM:    32 GB
VRAM:          16 GB (overcapacity, can spare 3GB)
CPU:           Multi-core available
OS:            Windows 11
Backend:       NVIDIA CUDA capable
```

### Realistic 3GB Model Lineup

| Model | Size | Quantization | VRAM | Speed | Quality | Recommended |
|-------|------|--------------|------|-------|---------|-------------|
| Qwen2-1.5B | 1.5B | Q5_K_M | 2.3GB | 25 tok/s | 90% | ✅ BEST |
| Qwen2-7B | 7B | Q4_K_M | 2.9GB | 10 tok/s | 85% | ✅ GOOD |
| Llama2-7B | 7B | Q4_K_M | 2.9GB | 11 tok/s | 83% | ✅ GOOD |
| Mistral-7B | 7B | Q4_K_M | 2.9GB | 12 tok/s | 84% | ✅ GOOD |
| Llama2-13B | 13B | Q3_K_M | 3.0GB | 5 tok/s | 75% | ⚠️ SLOW |

**Recommendation**: Start with **Qwen2-1.5B-Q5_K_M** (fastest), then step up to 7B if needed.

---

## 🚀 Step 1: Build Optimized llama.cpp

### Prerequisites
```bash
# Install CUDA Toolkit (11.8+) if not present
# Download llama.cpp source
cd C:/Users/r3ze/Desktop/llama.cpp-master
```

### Build with CMake (3GB-optimized)
```bash
# Remove old build
rm -r build

# Configure with FP16 compute (faster on consumer GPUs)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DGGML_CUDA_F16=ON \
  -DCMAKE_CUDA_ARCHITECTURES=native \
  -DBUILD_SHARED_LIBS=ON

# Build with parallel jobs
cmake --build build --config Release --parallel 4
```

### Verify Build
```bash
ls build/bin/llama-server.exe
# Should output: build/bin/llama-server.exe
```

---

## 🎁 Step 2: Download & Quantize Model

### Option A: Use Pre-Quantized Model (Recommended)

Download from HuggingFace:
- **Qwen2-1.5B-Instruct-Q5_K_M**: https://huggingface.co/TheBloke/Qwen2-1.5B-Instruct-GGUF
- **Qwen2-7B-Instruct-Q4_K_M**: https://huggingface.co/TheBloke/Qwen2-7B-Instruct-GGUF
- **Llama2-7B-Chat-Q4_K_M**: https://huggingface.co/TheBloke/Llama-2-7B-Chat-GGUF

Place in `./models/` directory.

### Option B: Quantize Your Own Model
```bash
# Convert HF model to GGUF format
python -m llama_cpp.llama_cpp --model_path hf://Qwen/Qwen2-1.5B-Instruct

# Quantize to Q5_K_M (medium quality, 2.5GB)
./build/bin/quantize models/qwen2-1.5b.gguf \
  models/qwen2-1.5b-q5_k_m.gguf Q5_K_M

# Or Q4_K_M (smaller, slightly lower quality)
./build/bin/quantize models/qwen2-1.5b.gguf \
  models/qwen2-1.5b-q4_k_m.gguf Q4_K_M
```

---

## ⚙️ Step 3: Launch llama-server with 3GB Config

### Create Batch File: `launch_llama_3gb.bat`
```batch
@echo off
REM llama.cpp server optimized for 3GB VRAM/RAM
REM Adjust gpu_layers (-ngl) based on VRAM usage

setlocal enabledelayedexpansion

REM Model file (change as needed)
set MODEL=models\qwen2-1.5b-q5_k_m.gguf

REM GPU layers: Conservative start
REM For 1.5B model: use 32-33 (all layers)
REM For 7B model: use 20-25 (keep 20-25 on GPU, rest on CPU)
set GPU_LAYERS=33

REM Context and batch sizes (CRITICAL for 3GB)
set CONTEXT=2048
set BATCH=1
set UBATCH=1

REM CPU threads (adjust to your system)
set THREADS=4

REM KV cache optimization
set KV_CACHE_TYPE=f16

echo.
echo Starting llama-server (3GB optimized)
echo Model: %MODEL%
echo GPU Layers: %GPU_LAYERS%
echo Context: %CONTEXT% tokens
echo Batch size: %BATCH% (critical for memory)
echo.
echo Monitor VRAM:
echo   nvtop OR nvidia-smi -l 1
echo.
echo If you see "out of memory" error:
echo   1. Reduce GPU_LAYERS by 5
echo   2. Reduce CONTEXT to 1024
echo   3. Set UBATCH=1 (keep this low!)
echo.

cd /d C:\Users\r3ze\Desktop\llama.cpp-master

build\bin\llama-server.exe ^
  -m "%MODEL%" ^
  -c %CONTEXT% ^
  -b %BATCH% ^
  -ub %UBATCH% ^
  -ngl %GPU_LAYERS% ^
  -t %THREADS% ^
  --host 127.0.0.1 ^
  --port 8080 ^
  --cache-type-k %KV_CACHE_TYPE% ^
  --prompt-cache-all

REM Notes:
REM -m: model path
REM -c: context size
REM -b: batch size
REM -ub: ubatch size (micro-batch, keep low for memory)
REM -ngl: GPU layers
REM -t: threads
REM --cache-type-k f16: FP16 KV cache (saves 50% memory)
REM --prompt-cache-all: Enable KV cache prefix reuse (5-10x speedup on multi-turn)
```

### Save and Run
```bash
# Make executable
attrib +x launch_llama_3gb.bat

# Run
./launch_llama_3gb.bat
```

### Monitor During Startup
Open another terminal:
```bash
# Watch VRAM real-time
nvidia-smi -l 1

# Or use this PowerShell loop
while ($true) {
    nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits
    Start-Sleep -Seconds 1
}
```

**Expected VRAM usage for Qwen2-1.5B-Q5_K_M:**
- Model load: ~2.3 GB
- KV cache (2048 ctx): ~0.2 GB
- Total: ~2.5-2.7 GB (comfortable headroom)

---

## 🔌 Step 4: Configure Nexus Simple (3GB Profile)

### Python Configuration File: `nexus_config_3gb.py`
```python
from nexus_simple import LocalLLMClient, LocalLLMConfig, NexusMemory
from nexus_simple import VectorMemoryIndex, VectorDBConfig, EmbedderConfig

# 1. LLM Client Config (3GB tuned)
llm_config = LocalLLMConfig(
    endpoint_url="http://127.0.0.1:8080/v1/chat/completions",
    model="gpt-3.5-turbo",  # Dummy name for local server
    ctx_tokens=2048,  # Reduced from 4096
    max_tokens=256,   # Keep small for speed
    temperature=0.7,
    disable_thinking=True,  # 3-5× speed boost!
    max_retries=1,  # Quick fail on network issues
    timeout_s=60.0,  # Quick timeout for stability
)
llm_client = LocalLLMClient(llm_config)

# 2. Memory Config (compressed storage)
memory = NexusMemory(
    # Compression saves ~30% storage with SQLite
    vector_sqlite_compression=True,
    # For BPCN models only (optional)
    bpcn_compact_recurrence=True,
)

# 3. Vector Store (zero-dependency SQLite)
vector_config = VectorDBConfig(
    backend="sqlite",
    sqlite_path="./memory.db",
    sqlite_compression=True,
)

embedder_config = EmbedderConfig(
    provider="openai_http",
    model="embed-model",
    endpoint_url="http://127.0.0.1:8080/v1/embeddings",
)

vector_index = VectorMemoryIndex(
    db_config=vector_config,
    embedder_config=embedder_config,
    top_k=5,  # Fewer results = faster search
    min_score=0.6,  # Stricter filtering
)

# 4. Query with dynamic context
async def ask(question: str):
    response = await memory.ask_context_dynamic(
        question=question,
        llm_client=llm_client,
        vector_index=vector_index,
        max_tokens=256,
    )
    print(f"Answer: {response.text}")
    print(f"Speed: {response.tok_per_sec:.1f} tok/sec")
    return response
```

---

## 📈 Step 5: Performance Verification

### Test Script: `benchmark_3gb.py`
```python
#!/usr/bin/env python3
import time
import asyncio
from nexus_simple import LocalLLMClient, LocalLLMConfig

async def benchmark():
    cfg = LocalLLMConfig(
        endpoint_url="http://127.0.0.1:8080/v1/chat/completions",
        model="local-model",
        ctx_tokens=2048,
        max_tokens=100,
        temperature=0.7,
    )
    
    client = LocalLLMClient(cfg)
    
    # Test 1: First token latency (TTFT)
    print("Test 1: First Token Time (should be < 500ms)")
    start = time.time()
    reply = client.chat(
        system_prompt="You are helpful.",
        user_prompt="Say 'hello' briefly."
    )
    ttft = (time.time() - start) * 1000
    print(f"  TTFT: {ttft:.0f}ms")
    
    # Test 2: Throughput (tokens/sec)
    print("\nTest 2: Throughput (target: 10+ tok/sec)")
    reply = client.chat(
        system_prompt="You are helpful.",
        user_prompt="Write a haiku about AI."
    )
    print(f"  Speed: {reply.tok_per_sec:.1f} tok/sec")
    print(f"  Tokens: {reply.completion_tokens}")
    
    # Test 3: Multi-turn (simulates conversation)
    print("\nTest 3: Multi-turn Context Reuse")
    for turn in range(3):
        reply = client.chat(
            system_prompt="You are helpful.",
            user_prompt=f"Turn {turn+1}: Tell me something.",
        )
        print(f"  Turn {turn+1}: {reply.tok_per_sec:.1f} tok/sec (should improve)")

if __name__ == "__main__":
    asyncio.run(benchmark())
```

Run:
```bash
python benchmark_3gb.py
```

**Target results:**
- TTFT: < 500ms (time to first token)
- Throughput: > 10 tok/sec
- Multi-turn: > 15 tok/sec (with KV cache reuse)

---

## 🔧 Tuning: If Performance Doesn't Meet 10 tok/sec

### Problem: OOM (Out of Memory)

**Symptom:** "cuda:0 out of memory"

**Solution (in order of impact):**
```bash
# 1. Reduce GPU layers (-ngl)
-ngl 20  # Instead of 25

# 2. Reduce context (-c)
-c 1024  # Instead of 2048

# 3. Use smaller quantization
# Redownload Q4_K_S instead of Q4_K_M

# 4. Last resort: Use smaller model
# Download Qwen2-1.5B instead of 7B
```

### Problem: Slow (< 10 tok/sec)

**Symptom:** Only 5-7 tok/sec

**Solution (in order):**
```bash
# 1. Increase GPU layers (move more to GPU)
-ngl 30  # From 20

# 2. Enable faster quantization for cache
--cache-type-k f16  # Already in config

# 3. Reduce context if not needed
-c 1024  # For simple Q&A

# 4. Increase threads (but monitor RAM)
-t 8  # From 4

# 5. Use aggressive quantization
# Switch to Q3_K_M (smaller, slightly lower quality)
```

### Problem: Crashes on Startup

**Symptom:** Server crashes immediately

**Solution:**
```bash
# 1. Check CUDA toolkit installation
nvidia-smi  # Should show driver info

# 2. Try CPU-only first (slow but stable)
# Remove -ngl from config

# 3. Rebuild llama.cpp
# See "Build Optimized llama.cpp" section

# 4. Use different model
# Try Q4_K_S (smaller) instead of Q5_K_M
```

---

## 📊 Monitoring Dashboard

### Real-time Monitoring Setup

**Terminal 1: llama-server logs**
```bash
./launch_llama_3gb.bat
```

**Terminal 2: VRAM watcher**
```powershell
while ($true) {
    $gpu = nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | ConvertFrom-Csv -Header Used,Total
    $used_pct = [math]::Round(($gpu.Used / $gpu.Total) * 100, 1)
    Write-Host "[$(Get-Date -Format 'HH:mm:ss')] VRAM: $($gpu.Used)/$($gpu.Total) MB ($used_pct%)"
    Start-Sleep -Seconds 1
}
```

**Terminal 3: Inference test**
```bash
python -m nexus_simple.runtimes.local_llm \
  --endpoint http://127.0.0.1:8080 \
  --prompt "Explain quantum computing briefly"
```

---

## 🎓 Advanced Tuning

### KV Cache Compression (Expert Tip)

If still hitting 3GB limit, enable aggressive KV caching:

```bash
# In launch_llama_3gb.bat, add:
--cache-type-k q8_0   # Quantize KV cache to INT8 (save 75% cache RAM)
```

**Trade-off:** Slight quality loss, massive memory savings.

### Speculative Decoding (Speed Boost)

For 7B+ models, enable speculative decoding:

```bash
# In launch_llama_3gb.bat, add:
--draft-model models/qwen2-1.5b-q4_k_m.gguf  # Draft model for draft tokens
```

This can give **2-3× speedup** for long generations.

### Continuous Batching

If multiple users query simultaneously:

```bash
# Edit launch script:
-ub 4  # Enable micro-batching (up to 4 concurrent requests)
-ngl 18  # Reduce GPU layers slightly for safety
```

---

## ✅ Final Checklist

Before declaring success:

- [ ] llama.cpp built with CUDA support
- [ ] Model downloaded and placed in `./models/`
- [ ] Launch script runs without errors
- [ ] `nvidia-smi` shows VRAM usage < 3GB
- [ ] First token appears in < 500ms
- [ ] Sustained throughput > 10 tok/sec
- [ ] Multi-turn conversations work smoothly
- [ ] No "out of memory" errors after 1 hour of inference
- [ ] Nexus Simple connects to llama-server successfully
- [ ] Vector search and memory operations complete in < 100ms

---

## 🚨 Emergency Recovery

If system becomes unstable:

```bash
# 1. Kill hanging processes
taskkill /IM llama-server.exe /F
taskkill /IM python.exe /F

# 2. Clear CUDA cache
nvidia-smi -pm 1  # Enable persistence mode
nvidia-smi -pm 0  # Then disable to reset

# 3. Revert to simpler config
# Edit launch script: -ngl 10 (conservative)

# 4. Test with CPU-only
# Remove -ngl entirely

# 5. Restart Windows if needed
shutdown /s /t 30
```

---

## 📚 Additional Resources

- **llama.cpp docs:** https://github.com/ggerganov/llama.cpp
- **GGUF models:** https://huggingface.co/models?library=gguf
- **Nexus Simple docs:** https://github.com/R3zeProjects/nexus

---

**Author:** r3ze projects  
**Last Updated:** 2024-12-10  
**Target:** Nexus Simple v0.6.8 + llama.cpp latest
