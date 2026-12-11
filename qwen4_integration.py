#!/usr/bin/env python3
"""
Qwen4-35B-A3B Integration for nexus_simple
Optimized profiles and utilities for inference with 3GB VRAM/RAM constraints.
"""

import os
import subprocess
import logging
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Dict, Any
import time
import json

logger = logging.getLogger(__name__)

QWEN_MODEL_PATH = r"C:\Users\r3ze\.cache\huggingface\hub\models--Abiray--Qwen4-35B-A3B-Uncensored-abliterated-i1-GGUF\snapshots\f9ebb3e9b658c49927a4b7b45891cf0bc307ef2c\Qwen4-35B-A3B-Uncensored-i1-Q5_K_M.gguf"
LLAMA_PRISM_BIN = Path(r"C:\Users\r3ze\Downloads\llama-prism-bin")

@dataclass
class Qwen4Config:
    """Qwen4-35B-A3B optimized configuration"""
    model_path: str = QWEN_MODEL_PATH
    llama_cli_path: str = str(LLAMA_PRISM_BIN / "llama-cli.exe")

    # Memory constraints
    gpu_layers: int = 20          # Adapt to available VRAM
    main_gpu: int = 0
    split_mode: str = "row"

    # Context & inference
    context_size: int = 2048
    batch_size: int = 16
    threads: int = 8

    # Speed tuning (critical for 3GB)
    disable_cache: bool = False
    rope_scaling: str = "linear"
    rope_freq_base: float = 500000.0
    rope_freq_scale: float = 1.0

    # Inference params
    temperature: float = 0.7
    top_p: float = 0.95
    top_k: int = 40

    # Timeout
    timeout_sec: int = 120

class Qwen4ManagerCLI:
    """Direct llama.cpp CLI wrapper for Qwen4"""

    def __init__(self, config: Qwen4Config):
        self.config = config
        self._verify_paths()

    def _verify_paths(self):
        """Verify model and binary paths exist"""
        model_path = Path(self.config.model_path)
        cli_path = Path(self.config.llama_cli_path)

        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        if not cli_path.exists():
            raise FileNotFoundError(f"llama-cli not found: {cli_path}")

    def inference(
        self,
        prompt: str,
        max_tokens: int = 256,
        temperature: Optional[float] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Run single inference with Qwen4.
        Returns: {output, tokens_in, tokens_out, elapsed_ms, speed_tps}
        """
        temp = temperature if temperature is not None else self.config.temperature

        cmd = [
            self.config.llama_cli_path,
            "-m", self.config.model_path,
            "-n", str(max_tokens),
            "-c", str(self.config.context_size),
            "-b", str(self.config.batch_size),
            "-t", str(self.config.threads),
            "-ngl", str(self.config.gpu_layers),
            "-temp", str(temp),
            "-top-p", str(self.config.top_p),
            "-top-k", str(self.config.top_k),
            "-p", prompt,
        ]

        try:
            start_time = time.time()
            result = subprocess.run(
                cmd,
                capture_output=True,
                timeout=self.config.timeout_sec,
                text=True
            )
            elapsed = (time.time() - start_time) * 1000  # ms

            # Parse output
            output = result.stdout.strip()
            tokens_in = len(prompt.split())
            tokens_out = max_tokens  # Approximate
            speed_tps = (tokens_out / elapsed * 1000) if elapsed > 0 else 0

            return {
                'output': output,
                'tokens_in': tokens_in,
                'tokens_out': tokens_out,
                'elapsed_ms': elapsed,
                'speed_tps': speed_tps,
                'success': result.returncode == 0,
            }
        except subprocess.TimeoutExpired:
            logger.error(f"Inference timeout after {self.config.timeout_sec}s")
            raise
        except Exception as e:
            logger.error(f"Inference failed: {e}")
            raise

    def benchmark(self, num_runs: int = 5) -> Dict[str, float]:
        """Benchmark inference speed over multiple runs"""
        logger.info(f"Running {num_runs} benchmark iterations...")

        test_prompt = "Tell me about artificial intelligence in 100 words. " * 3
        max_tokens = 100

        results = []
        for i in range(num_runs):
            try:
                result = self.inference(test_prompt, max_tokens=max_tokens)
                results.append(result)
                logger.info(f"Run {i+1}/{num_runs}: {result['speed_tps']:.2f} tok/s")
            except Exception as e:
                logger.error(f"Run {i+1} failed: {e}")

        if not results:
            raise RuntimeError("All benchmark runs failed")

        speeds = [r['speed_tps'] for r in results]
        return {
            'avg_tps': sum(speeds) / len(speeds),
            'max_tps': max(speeds),
            'min_tps': min(speeds),
            'runs': num_runs,
            'results': results,
        }

@dataclass
class Qwen4OptimizationPresets:
    """Pre-tuned optimization presets for different scenarios"""

    @staticmethod
    def for_fast_rewrite() -> Qwen4Config:
        """Ultra-fast rewriting (prioritize speed over quality) - 4GB VRAM/RAM"""
        return Qwen4Config(
            gpu_layers=25,      # More GPU layers with 4GB available
            context_size=2048,  # Larger context
            batch_size=16,
            threads=12,
            temperature=0.5,
        )

    @staticmethod
    def for_quality_rewrite() -> Qwen4Config:
        """Better quality output (balanced speed/quality) - 4GB VRAM/RAM"""
        return Qwen4Config(
            gpu_layers=28,      # Aggressive GPU layer loading
            context_size=4096,  # Larger context for quality
            batch_size=32,
            threads=16,
            temperature=0.7,
        )

    @staticmethod
    def for_max_throughput() -> Qwen4Config:
        """Maximum throughput for batch processing - 4GB VRAM/RAM"""
        return Qwen4Config(
            gpu_layers=30,      # Maximum GPU layers
            context_size=2048,  # Balanced
            batch_size=64,      # Large batch for throughput
            threads=16,
            temperature=0.6,
        )

    @staticmethod
    def for_memory_constrained() -> Qwen4Config:
        """Conservative 4GB VRAM/RAM constraint"""
        return Qwen4Config(
            gpu_layers=20,      # Conservative GPU layers
            context_size=1024,  # Still reasonable context
            batch_size=8,
            threads=8,
            temperature=0.5,
        )

    @staticmethod
    def for_production() -> Qwen4Config:
        """Production-tuned: balanced quality, speed, stability"""
        return Qwen4Config(
            gpu_layers=26,
            context_size=3072,
            batch_size=24,
            threads=14,
            temperature=0.65,
        )

def benchmark_all_presets() -> Dict[str, Any]:
    """Benchmark all optimization presets"""
    logger.info("Benchmarking all optimization presets...")

    results = {}
    presets = {
        'fast_rewrite': Qwen4OptimizationPresets.for_fast_rewrite(),
        'quality_rewrite': Qwen4OptimizationPresets.for_quality_rewrite(),
        'max_throughput': Qwen4OptimizationPresets.for_max_throughput(),
        'memory_constrained': Qwen4OptimizationPresets.for_memory_constrained(),
    }

    for preset_name, config in presets.items():
        try:
            logger.info(f"\n=== Benchmarking {preset_name} ===")
            manager = Qwen4ManagerCLI(config)
            bench_result = manager.benchmark(num_runs=3)
            results[preset_name] = bench_result
            logger.info(f"{preset_name}: avg={bench_result['avg_tps']:.2f} tok/s")
        except Exception as e:
            logger.error(f"Failed to benchmark {preset_name}: {e}")
            results[preset_name] = {'error': str(e)}

    return results

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s'
    )

    # Run benchmarks
    results = benchmark_all_presets()

    # Save results
    output_file = Path(r"C:\Users\r3ze\Downloads\results") / "qwen4_presets_benchmark.json"
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)

    logger.info(f"\nResults saved to {output_file}")
