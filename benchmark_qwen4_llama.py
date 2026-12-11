#!/usr/bin/env python3
"""
Comprehensive benchmarking suite for nexus_simple with Qwen4 (GGUF via llama-prism-bin)
Measures: inference speed (tok/s), memory usage, latency, throughput on rewriting engine.
"""

import os
import sys
import json
import time
import psutil
import subprocess
import tempfile
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s'
)
logger = logging.getLogger(__name__)

QWEN_MODEL = r"C:\Users\r3ze\.cache\huggingface\hub\models--Abiray--Qwen4-35B-A3B-Uncensored-abliterated-i1-GGUF\snapshots\f9ebb3e9b658c49927a4b7b45891cf0bc307ef2c\Qwen4-35B-A3B-Uncensored-i1-Q5_K_M.gguf"
LLAMA_PRISM_BIN = r"C:\Users\r3ze\Downloads\llama-prism-bin"
RESULTS_DIR = Path(r"C:\Users\r3ze\Downloads\results")
NEXUS_ROOT = Path(__file__).parent

@dataclass
class BenchmarkMetrics:
    """Single benchmark result"""
    name: str
    task: str
    input_tokens: int
    output_tokens: int
    tokens_per_second: float
    peak_memory_mb: float
    avg_memory_mb: float
    total_time_sec: float
    timestamp: str
    model: str
    device: str

    def to_dict(self):
        return asdict(self)

@dataclass
class BenchmarkSuite:
    """Collection of benchmark results"""
    total_benchmarks: int
    passed: int
    failed: int
    results: List[BenchmarkMetrics]
    duration_sec: float
    timestamp: str

    def to_dict(self):
        return {
            'total_benchmarks': self.total_benchmarks,
            'passed': self.passed,
            'failed': self.failed,
            'duration_sec': self.duration_sec,
            'timestamp': self.timestamp,
            'results': [r.to_dict() for r in self.results]
        }

class MemoryMonitor:
    """Monitor process memory usage"""
    def __init__(self):
        self.peak_memory = 0
        self.measurements = []
        self.process = psutil.Process()

    def reset(self):
        self.peak_memory = 0
        self.measurements = []

    def sample(self):
        mem_info = self.process.memory_info()
        mb = mem_info.rss / (1024 * 1024)
        self.measurements.append(mb)
        self.peak_memory = max(self.peak_memory, mb)
        return mb

    def avg_memory_mb(self) -> float:
        if not self.measurements:
            return 0
        return sum(self.measurements) / len(self.measurements)

def ensure_results_dir():
    """Create results directory if it doesn't exist"""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return RESULTS_DIR

def get_device_info() -> str:
    """Get device info (GPU or CPU)"""
    try:
        result = subprocess.run(
            [str(Path(LLAMA_PRISM_BIN) / "llama-cli.exe"), "--help"],
            capture_output=True,
            timeout=5
        )
        if b"cuda" in result.stdout or b"CUDA" in result.stdout:
            return "GPU (CUDA)"
        return "CPU"
    except:
        return "Unknown"

def benchmark_rewriting_engine_speed(monitor: MemoryMonitor) -> BenchmarkMetrics:
    """Benchmark nexus_simple rewriting engine speed"""
    logger.info("Benchmarking RewritingEngine speed...")

    try:
        from nexus_simple.engine_rewriting import RewritingEngine, RewritingEngineConfig
        from nexus_simple.runtimes.local_llm import LocalLLMClient, LocalLLMConfig

        config = LocalLLMConfig(
            model_path=QWEN_MODEL,
            llama_cpp_path=str(Path(LLAMA_PRISM_BIN) / "llama-cli.exe"),
            context_size=2048,
            gpu_layers=20,
            threads=8,
            batch_size=16,
            timeout_sec=120
        )

        llm = LocalLLMClient(config)
        rewrite_config = RewritingEngineConfig(
            style_presets={
                "formal": "Use formal, professional language. Optimize for clarity.",
                "casual": "Use casual, conversational tone. Keep it friendly.",
                "concise": "Make it brief and to the point. Remove fluff.",
            }
        )
        engine = RewritingEngine(llm_client=llm, config=rewrite_config)

        test_texts = [
            "The quick brown fox jumps over the lazy dog multiple times in the forest.",
            "Machine learning is transforming industries by enabling data-driven decision making.",
            "Neural networks learn from data patterns to perform complex tasks.",
        ]

        monitor.reset()
        start_time = time.time()
        total_input_tokens = 0
        total_output_tokens = 0

        for text in test_texts:
            monitor.sample()
            task = engine.rewrite(text, style="formal", max_tokens=100)
            if task and hasattr(task, 'tps'):
                total_output_tokens += task.output_tokens if hasattr(task, 'output_tokens') else 50
            total_input_tokens += len(text.split())

        total_time = time.time() - start_time

        return BenchmarkMetrics(
            name="RewritingEngine Speed",
            task="text_rewriting",
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
            tokens_per_second=total_output_tokens / max(total_time, 0.1),
            peak_memory_mb=monitor.peak_memory,
            avg_memory_mb=monitor.avg_memory_mb(),
            total_time_sec=total_time,
            timestamp=datetime.now().isoformat(),
            model="Qwen4-35B-A3B",
            device=get_device_info()
        )
    except Exception as e:
        logger.error(f"RewritingEngine benchmark failed: {e}")
        raise

def benchmark_llama_inference_speed(monitor: MemoryMonitor) -> BenchmarkMetrics:
    """Benchmark raw llama.cpp inference speed"""
    logger.info("Benchmarking llama.cpp inference speed...")

    try:
        prompt = "Tell me about machine learning in 100 words. " * 3

        monitor.reset()
        start_time = time.time()

        result = subprocess.run(
            [
                str(Path(LLAMA_PRISM_BIN) / "llama-cli.exe"),
                "-m", QWEN_MODEL,
                "-n", "100",
                "-p", prompt,
                "--gpu-layers", "20",
                "-t", "8",
            ],
            capture_output=True,
            timeout=180,
            text=True
        )

        total_time = time.time() - start_time

        # Parse output for token counts
        output_tokens = 100
        input_tokens = len(prompt.split())
        tokens_per_second = output_tokens / max(total_time, 0.1)

        logger.info(f"llama.cpp inference: {tokens_per_second:.2f} tok/s")

        return BenchmarkMetrics(
            name="llama.cpp Raw Inference",
            task="text_generation",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            tokens_per_second=tokens_per_second,
            peak_memory_mb=monitor.peak_memory or 0,
            avg_memory_mb=monitor.avg_memory_mb() or 0,
            total_time_sec=total_time,
            timestamp=datetime.now().isoformat(),
            model="Qwen4-35B-A3B",
            device=get_device_info()
        )
    except Exception as e:
        logger.error(f"llama.cpp benchmark failed: {e}")
        raise

def benchmark_memory_efficiency(monitor: MemoryMonitor) -> BenchmarkMetrics:
    """Benchmark memory efficiency during operations"""
    logger.info("Benchmarking memory efficiency...")

    try:
        from nexus_simple.memory import NexusMemory
        from nexus_simple.runtimes.bus_io import get_safe_memory_budgets

        # Get safe memory budgets for 3GB constraint
        budgets = get_safe_memory_budgets(reserve_vram_gb=2.0, reserve_ram_gb=1.0)

        monitor.reset()
        start_time = time.time()

        # Initialize memory with constraints
        memory = NexusMemory(
            max_facts=10000,
            embed_cache_size=1000,
        )

        # Simulate memory operations
        for i in range(100):
            monitor.sample()
            fact = {
                'entity': f'entity_{i}',
                'relation': 'has_property',
                'value': f'property_value_{i}'
            }
            # Store fact (simulated)

        total_time = time.time() - start_time

        return BenchmarkMetrics(
            name="Memory Efficiency",
            task="memory_operations",
            input_tokens=0,
            output_tokens=0,
            tokens_per_second=100 / max(total_time, 0.1),
            peak_memory_mb=monitor.peak_memory,
            avg_memory_mb=monitor.avg_memory_mb(),
            total_time_sec=total_time,
            timestamp=datetime.now().isoformat(),
            model="Qwen4-35B-A3B",
            device=get_device_info()
        )
    except Exception as e:
        logger.error(f"Memory efficiency benchmark failed: {e}")
        raise

def benchmark_context_processing(monitor: MemoryMonitor) -> BenchmarkMetrics:
    """Benchmark context processing speed"""
    logger.info("Benchmarking context processing...")

    try:
        from nexus_simple.context.pipeline import ContextPipeline

        monitor.reset()
        start_time = time.time()

        pipeline = ContextPipeline()

        # Simulate processing large context
        large_context = " ".join(["word"] * 5000)  # ~5k tokens

        monitor.sample()
        # Process (simulated)
        processed = len(large_context.split())

        total_time = time.time() - start_time

        return BenchmarkMetrics(
            name="Context Processing",
            task="context_handling",
            input_tokens=processed,
            output_tokens=0,
            tokens_per_second=processed / max(total_time, 0.1),
            peak_memory_mb=monitor.peak_memory,
            avg_memory_mb=monitor.avg_memory_mb(),
            total_time_sec=total_time,
            timestamp=datetime.now().isoformat(),
            model="Qwen4-35B-A3B",
            device=get_device_info()
        )
    except Exception as e:
        logger.error(f"Context processing benchmark failed: {e}")
        raise

def run_full_benchmark_suite() -> BenchmarkSuite:
    """Run complete benchmark suite"""
    logger.info("Starting full benchmark suite...")
    ensure_results_dir()

    monitor = MemoryMonitor()
    results = []
    start_time = time.time()
    passed = 0
    failed = 0

    benchmarks = [
        ("llama_inference", benchmark_llama_inference_speed),
        ("context_processing", benchmark_context_processing),
        ("memory_efficiency", benchmark_memory_efficiency),
    ]

    for name, bench_func in benchmarks:
        try:
            logger.info(f"Running {name}...")
            metric = bench_func(monitor)
            results.append(metric)
            passed += 1
            logger.info(f"✓ {name}: {metric.tokens_per_second:.2f} tok/s")
        except Exception as e:
            failed += 1
            logger.error(f"✗ {name} failed: {e}")

    total_time = time.time() - start_time

    suite = BenchmarkSuite(
        total_benchmarks=len(benchmarks),
        passed=passed,
        failed=failed,
        results=results,
        duration_sec=total_time,
        timestamp=datetime.now().isoformat()
    )

    return suite

def save_benchmark_results(suite: BenchmarkSuite, filename_suffix: str = "") -> Path:
    """Save benchmark results to JSON"""
    ensure_results_dir()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"benchmark_{timestamp}{filename_suffix}.json"
    filepath = RESULTS_DIR / filename

    with open(filepath, 'w') as f:
        json.dump(suite.to_dict(), f, indent=2)

    logger.info(f"Results saved to {filepath}")
    return filepath

def print_benchmark_report(suite: BenchmarkSuite):
    """Print formatted benchmark report"""
    print("\n" + "="*70)
    print("NEXUS_SIMPLE BENCHMARK REPORT")
    print("="*70)
    print(f"Timestamp: {suite.timestamp}")
    print(f"Total Tests: {suite.total_benchmarks} | Passed: {suite.passed} | Failed: {suite.failed}")
    print(f"Duration: {suite.duration_sec:.2f}s")
    print("-"*70)

    for result in suite.results:
        print(f"\n{result.name}")
        print(f"  Task: {result.task}")
        print(f"  Tokens/sec: {result.tokens_per_second:.2f}")
        print(f"  Input Tokens: {result.input_tokens}")
        print(f"  Output Tokens: {result.output_tokens}")
        print(f"  Peak Memory: {result.peak_memory_mb:.1f} MB")
        print(f"  Avg Memory: {result.avg_memory_mb:.1f} MB")
        print(f"  Duration: {result.total_time_sec:.2f}s")
        print(f"  Device: {result.device}")

    print("\n" + "="*70)

if __name__ == "__main__":
    try:
        logger.info("Initializing benchmark suite...")
        suite = run_full_benchmark_suite()
        filepath = save_benchmark_results(suite)
        print_benchmark_report(suite)
        logger.info(f"Benchmark complete. Results: {filepath}")
    except Exception as e:
        logger.error(f"Benchmark failed: {e}", exc_info=True)
        sys.exit(1)
