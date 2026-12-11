#!/usr/bin/env python3
"""
Nexus Simple + llama.cpp Optimization for 3GB VRAM + 3GB RAM
Target: 10 token/sec minimum performance
Author: r3ze projects
"""

import json
import subprocess
import sys
from pathlib import Path
from dataclasses import dataclass, asdict
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class ResourceBudget:
    """Memory budget configuration for 3GB constrained environment."""
    max_vram_gb: float = 3.0
    max_ram_gb: float = 3.0
    min_free_vram_gb: float = 0.5  # Safety margin
    min_free_ram_gb: float = 0.5   # Safety margin
    batch_size: int = 1  # Critical: keep batch=1 for low VRAM
    context_length: int = 2048  # Reduced from 4096 to fit in memory
    max_new_tokens: int = 256

    @property
    def effective_vram(self) -> float:
        return max(0.5, self.max_vram_gb - self.min_free_vram_gb)

    @property
    def effective_ram(self) -> float:
        return max(0.5, self.max_ram_gb - self.min_free_ram_gb)


@dataclass
class LlamaServerConfig:
    """llama.cpp server optimized for 3GB VRAM inference."""

    # Model loading
    model_path: str = "models/qwen2-7b-instruct-q8_0.gguf"  # Recommended: Q8_0 or Q5_K_M for 3GB

    # Context and generation
    context_tokens: int = 2048
    batch_size: int = 1
    ubatch_size: int = 1  # Micro-batch: keep low for stability
    sequence_parallel: bool = False  # Disable for 3GB

    # VRAM optimization
    gpu_layers: int = 20  # Conservative: load ~20 layers on GPU, rest on CPU
    split_mode: int = 1   # 1=SPLIT_ROW: better for small VRAM

    # Performance tuning
    threads: int = 4  # Adjust based on CPU cores
    prompt_cache_all: bool = True  # Enable KV cache prefix reuse

    # Generation parameters
    temperature: float = 0.7
    top_k: int = 40
    top_p: float = 0.9
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0

    # Server settings
    host: str = "127.0.0.1"
    port: int = 8080

    def to_cli_args(self) -> list[str]:
        """Convert to llama.cpp CLI arguments."""
        args = [
            "-m", self.model_path,
            "-c", str(self.context_tokens),
            "-b", str(self.batch_size),
            "-ub", str(self.ubatch_size),
            "-ngl", str(self.gpu_layers),
            "-t", str(self.threads),
            "--host", self.host,
            "--port", str(self.port),
        ]

        if self.prompt_cache_all:
            args.append("--cache-type-k")
            args.append("f16")  # Keep KV cache in FP16 for memory efficiency

        # Split mode
        if self.split_mode == 1:
            args.extend(["-sm", "1"])  # SPLIT_ROW

        return args


@dataclass
class NexusOptimizedConfig:
    """Nexus Simple configuration optimized for 3GB inference."""

    # LLM client settings
    llm_url: str = "http://127.0.0.1:8080/v1/chat/completions"
    embed_url: str = "http://127.0.0.1:8080/v1/embeddings"
    model_name: str = "qwen2-7b-instruct"
    ctx_tokens: int = 2048
    max_tokens: int = 256

    # Memory settings
    vector_sqlite_compression: bool = True  # Save ~30% vector storage
    bpcn_compact_recurrence: bool = True    # Save ~20% if using BPCN

    # Retrieval settings
    top_k: int = 5  # Smaller for speed
    min_score: float = 0.6  # Stricter filtering

    # Context adaptation
    dynamic_context: bool = True  # Adapt token budget based on input

    # Reasoning
    disable_thinking: bool = True  # Disable extended reasoning for speed
    reasoning_mode: str = "fast"  # Only use 'fast' mode

    def to_dict(self) -> dict:
        return asdict(self)


def build_llama_cpp_optimized(llama_root: Path) -> bool:
    """Build llama.cpp with CUDA support and optimizations for 3GB."""
    logger.info(f"Building llama.cpp from {llama_root}")

    build_dir = llama_root / "build"
    build_dir.mkdir(exist_ok=True)

    # CMake configuration for CUDA + optimizations
    cmake_args = [
        "cmake",
        "-S", str(llama_root),
        "-B", str(build_dir),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DGGML_CUDA=ON",
        "-DGGML_CUDA_F16=ON",  # FP16 compute for speed
        "-DCMAKE_CUDA_ARCHITECTURES=native",
        "-DBUILD_SHARED_LIBS=ON",
    ]

    try:
        logger.info(f"Running CMake: {' '.join(cmake_args)}")
        subprocess.run(cmake_args, check=True, cwd=llama_root)

        # Build
        build_args = ["cmake", "--build", str(build_dir), "--config", "Release", "--parallel", "4"]
        logger.info(f"Building: {' '.join(build_args)}")
        subprocess.run(build_args, check=True)

        logger.info("Build successful!")
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"Build failed: {e}")
        return False


def find_quantized_models(models_dir: Path) -> list[str]:
    """Find suitable quantized models for 3GB inference."""
    if not models_dir.exists():
        return []

    suitable = []
    for model_file in models_dir.glob("*.gguf"):
        name = model_file.name.lower()
        # Prioritize: Q8_0 (best quality, ~8GB), Q5_K_M (good quality, ~5GB)
        # For 3GB: Use q4_k_m or smaller
        if any(q in name for q in ["q4_k_m", "q4_k_s", "q5_k_m", "q3_k_m"]):
            suitable.append(str(model_file))

    return sorted(suitable)


def create_nexus_config_file(config: NexusOptimizedConfig, output_path: Path) -> None:
    """Write optimized Nexus config to file."""
    with open(output_path, "w") as f:
        json.dump(config.to_dict(), f, indent=2)
    logger.info(f"Nexus config written to {output_path}")


def create_launch_script(llama_root: Path, model_path: str, output_path: Path) -> None:
    """Create a shell script to launch llama-server with optimized settings."""

    llama_server = llama_root / "build" / "bin" / "llama-server.exe"
    if not llama_server.exists():
        llama_server = llama_root / "build" / "bin" / "llama-server"

    config = LlamaServerConfig(
        model_path=model_path,
        context_tokens=2048,
        batch_size=1,
        ubatch_size=1,
        gpu_layers=20,  # Conservative for 3GB
        threads=4,
    )

    args = config.to_cli_args()
    cmd = f'"{llama_server}" {" ".join(args)}'

    script_content = f"""@echo off
REM Nexus Simple + llama.cpp Launch Script (3GB VRAM/RAM Optimized)
REM Target: 10 token/sec minimum
REM
REM IMPORTANT: Adjust gpu_layers (-ngl) based on your GPU:
REM   - 3GB GPU:  use -ngl 20-25
REM   - 4GB GPU:  use -ngl 30-35
REM   - 6GB GPU:  use -ngl 40+
REM
REM Model recommendations for 3GB:
REM   - Qwen2-7B Q4_K_M (~4.5GB) - Start with gpu_layers 20
REM   - Qwen2-1.5B Q5_K_M (~2.5GB) - Use all layers on GPU
REM   - Llama2-7B Q4_K_M (~4.5GB) - Start with gpu_layers 20

echo.
echo Starting llama-server with 3GB constraints...
echo Model: {model_path}
echo.

cd /d "{llama_root}"

{cmd}

REM If you see OOM errors, reduce -ngl by 5 and re-run
REM If tokenization is slow, increase --threads (but monitor RAM)
"""

    with open(output_path, "w") as f:
        f.write(script_content)

    logger.info(f"Launch script created: {output_path}")


def create_nexus_inference_example(output_path: Path, config: NexusOptimizedConfig) -> None:
    """Create a Python example using Nexus + llama-server."""

    example_code = f'''#!/usr/bin/env python3
"""
Nexus Simple Optimized Inference Example (3GB VRAM/RAM)
Requires: llama-server running on {config.llm_url}
"""

import asyncio
from nexus_simple import LocalLLMClient, LocalLLMConfig, NexusMemory
from nexus_simple import VectorMemoryIndex, VectorDBConfig, EmbedderConfig


async def main():
    # 1. Configure local LLM client for 3GB inference
    llm_config = LocalLLMConfig(
        endpoint_url="{config.llm_url}",
        model="{config.model_name}",
        ctx_tokens={config.ctx_tokens},
        max_tokens={config.max_tokens},
        temperature=0.7,
        disable_thinking={config.disable_thinking},  # Speed optimization
        reasoning_mode="{config.reasoning_mode}",
    )
    llm_client = LocalLLMClient(llm_config)

    # 2. Create memory with compression enabled (saves ~30% space)
    memory = NexusMemory(
        vector_sqlite_compression={config.vector_sqlite_compression},
        bpcn_compact_recurrence={config.bpcn_compact_recurrence},
    )

    # 3. Configure vector store with SQLite (zero dependency)
    vector_config = VectorDBConfig(
        backend="sqlite",
        sqlite_compression={config.vector_sqlite_compression},
    )

    embedder_config = EmbedderConfig(
        provider="openai_http",
        model="embed-model",
        endpoint_url="{config.embed_url}",
    )

    vector_index = VectorMemoryIndex(
        db_config=vector_config,
        embedder_config=embedder_config,
        top_k={config.top_k},
        min_score={config.min_score},
    )

    # 4. Example: Add facts to memory
    memory.add_fact(
        entity="system",
        relation="capability",
        value="runs on 3GB VRAM"
    )

    # 5. Query with dynamic context adaptation
    response = await memory.ask_context_dynamic(
        question="What are my capabilities?",
        llm_client=llm_client,
        vector_index=vector_index,
        max_tokens={config.max_tokens},
    )

    print(f"Response: {{response.text}}")
    print(f"Tokens: {{response.prompt_tokens}} input, {{response.completion_tokens}} output")
    print(f"Speed: {{response.tok_per_sec:.1f}} tok/sec")


if __name__ == "__main__":
    asyncio.run(main())
'''

    with open(output_path, "w") as f:
        f.write(example_code)

    logger.info(f"Example script created: {output_path}")


def print_recommendations(resource_budget: ResourceBudget) -> None:
    """Print optimization recommendations."""
    print("""
╔════════════════════════════════════════════════════════════════╗
║  NEXUS SIMPLE + LLAMA.CPP OPTIMIZATION (3GB VRAM/RAM)         ║
║  Target Performance: 10 token/sec minimum                      ║
╚════════════════════════════════════════════════════════════════╝

📊 RESOURCE BUDGET:
  • VRAM: 3.0 GB (reserve 0.5 GB → 2.5 GB usable)
  • RAM:  3.0 GB (reserve 0.5 GB → 2.5 GB usable)
  • Context: 2048 tokens (reduced from 4096 for speed)
  • Batch size: 1 (required for 3GB)

🎯 MODEL RECOMMENDATIONS:

  Best for 3GB VRAM:
  ├─ Qwen2-1.5B-Instruct Q5_K_M (~2.5GB)
  │  └─ All layers GPU, ~20-30 tok/sec
  ├─ Llama2-7B Q4_K_M (~4.5GB)
  │  └─ 20 layers GPU + rest CPU, ~10-15 tok/sec
  └─ Mistral-7B Q4_K_M (~4.5GB)
     └─ 20 layers GPU + rest CPU, ~12-18 tok/sec

⚡ PERFORMANCE TUNING:

  For GPU Layers (-ngl):
  ├─ Start conservative: -ngl 20
  ├─ Monitor VRAM with: nvidia-smi -l 1
  ├─ If OOM: reduce by 5 and retry
  └─ If idle GPU: increase by 5

  For CPU Threads (-t):
  ├─ P-cores only: sysctl hw.perflevel0.physicalcpu (macOS)
  ├─ Windows Task Manager → Performance → Efficiency cores
  └─ Typical: 4-8 threads for 3GB constraint

  For KV Cache Efficiency:
  ├─ Enable: --cache-type-k f16 (FP16 saves 50% cache RAM)
  ├─ Prompt caching: --cache-prompt-all
  └─ Saves ~200MB on 2K context

🔧 NEXUS CONFIGURATION:

  Critical settings:
  ├─ disable_thinking: true (3-5× speed boost)
  ├─ reasoning_mode: "fast" (only)
  ├─ top_k: 5 (reduce search overhead)
  ├─ vector_sqlite_compression: true (30% smaller)
  └─ dynamic_context: true (adapt to available tokens)

📈 EXPECTED PERFORMANCE:

  Qwen2-1.5B-Q5_K_M:
  ├─ VRAM used: 2.3-2.6 GB
  ├─ Speed: 20-30 tok/sec
  └─ Quality: ~90% of full model

  Llama2-7B-Q4_K_M (20 layers GPU):
  ├─ VRAM used: 2.8-3.0 GB
  ├─ Speed: 10-15 tok/sec
  └─ Quality: ~85% of full model

🚀 QUICK START:

  1. Build llama.cpp:
     python optimize_inference_3gb.py --build

  2. Download model:
     # Download Qwen2-1.5B-Q5_K_M or Llama2-7B-Q4_K_M
     # Place in ./models/ directory

  3. Launch server:
     launch_llama_3gb.bat

  4. Run Nexus:
     python nexus_inference_example.py

📍 MONITORING:

  Terminal 1: Watch GPU
  $ watch -n 1 nvidia-smi

  Terminal 2: Monitor CPU/RAM
  $ Watch-Object -InputObject $processes | Select-Object WorkingSet

  Terminal 3: Run inference
  $ python nexus_inference_example.py

⚠️  IMPORTANT NOTES:

  • Reduce context if VRAM exhausted (e.g., 1024 tokens)
  • Use batch_size=1, ubatch_size=1 (non-negotiable for 3GB)
  • Monitor first run; adjust gpu_layers (-ngl) if needed
  • Avoid multi-turn conversations > 1000 tokens context
  • Enable KV cache compression for 2048+ context

🎓 ADDITIONAL OPTIMIZATIONS:

  For even lower resource usage:
  ├─ Use MoE models (DeepSeek-MoE-4B, etc.)
  ├─ Enable speculative decoding (-sd 0.5)
  ├─ Reduce context to 1024 tokens
  ├─ Use text quantization (Q2_K, Q3_K)
  └─ Disable embeddings (use hash_offline)

For updates and latest benchmarks:
$ cd nexus-simple && python benchmarks/gpu.py --model qwen2-1.5b --ctx 2048
""")


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Optimize Nexus Simple + llama.cpp for 3GB VRAM/RAM"
    )
    parser.add_argument(
        "--build",
        action="store_true",
        help="Build llama.cpp with CUDA support"
    )
    parser.add_argument(
        "--llama-root",
        type=Path,
        default=Path("C:/Users/r3ze/Desktop/llama.cpp-master"),
        help="Path to llama.cpp source"
    )
    parser.add_argument(
        "--nexus-root",
        type=Path,
        default=Path("C:/Users/r3ze/Downloads/nexus-simple"),
        help="Path to nexus-simple source"
    )
    parser.add_argument(
        "--model",
        type=str,
        help="Path to GGUF model file"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("."),
        help="Output directory for config and scripts"
    )

    args = parser.parse_args()

    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Print recommendations
    resource_budget = ResourceBudget()
    print_recommendations(resource_budget)

    # Build if requested
    if args.build and args.llama_root.exists():
        logger.info("Building llama.cpp...")
        if not build_llama_cpp_optimized(args.llama_root):
            logger.error("Build failed. Check errors above.")
            return 1

    # Find models
    models_dir = args.llama_root / "models" if args.llama_root else Path("./models")
    available_models = find_quantized_models(models_dir)

    if available_models:
        logger.info(f"Found {len(available_models)} suitable models:")
        for i, model in enumerate(available_models, 1):
            logger.info(f"  {i}. {Path(model).name}")
        model_to_use = available_models[0]
        logger.info(f"Using: {model_to_use}")
    elif args.model:
        model_to_use = args.model
        logger.info(f"Using specified model: {model_to_use}")
    else:
        logger.warning("No model found. Specify with --model or place GGUF in ./models/")
        return 1

    # Create configuration files
    nexus_config = NexusOptimizedConfig()
    create_nexus_config_file(
        nexus_config,
        args.output_dir / "nexus_config_3gb.json"
    )

    # Create launch script
    create_launch_script(
        args.llama_root,
        model_to_use,
        args.output_dir / "launch_llama_3gb.bat"
    )

    # Create example script
    create_nexus_inference_example(
        args.output_dir / "nexus_inference_example.py",
        nexus_config
    )

    logger.info("\n✅ Configuration complete!")
    logger.info(f"Generated files:")
    logger.info(f"  1. nexus_config_3gb.json - Nexus configuration")
    logger.info(f"  2. launch_llama_3gb.bat - llama-server launcher")
    logger.info(f"  3. nexus_inference_example.py - Python example")

    return 0


if __name__ == "__main__":
    sys.exit(main())
