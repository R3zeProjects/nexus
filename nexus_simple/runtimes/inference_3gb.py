#!/usr/bin/env python3
"""
Optimized Inference Backend for Rewriting Engine (3GB VRAM/RAM)
Provides drop-in configurations and utilities for LocalLLMClient tuning.
"""

from dataclasses import dataclass, field
from typing import Optional, Callable
import time
import asyncio
from pathlib import Path
import json


@dataclass
class InferenceProfile3GB:
    """Pre-tuned inference profiles for 3GB constraint."""

    # LocalLLMClient parameters
    endpoint_url: str = "http://127.0.0.1:8080/v1/chat/completions"
    model: str = "local-model"

    # Memory (critical for 3GB)
    ctx_tokens: int = 2048
    max_tokens: int = 256

    # Speed tuning
    temperature: float = 0.7
    disable_thinking: bool = True  # CRITICAL: 3-5× speed
    reasoning_mode: str = "fast"

    # Reliability
    max_retries: int = 1
    timeout_s: float = 60.0

    # Streaming
    stream: bool = False  # Set per-call, not here

    @staticmethod
    def for_fast_rewrite() -> "InferenceProfile3GB":
        """Ultra-fast rewriting (< 500ms latency) - optimized for 4GB."""
        return InferenceProfile3GB(
            ctx_tokens=2048,      # Larger context with 4GB
            max_tokens=256,       # Larger responses
            temperature=0.5,      # Deterministic
            disable_thinking=True,
        )

    @staticmethod
    def for_quality_rewrite() -> "InferenceProfile3GB":
        """Better quality (balanced for 4GB VRAM/RAM)."""
        return InferenceProfile3GB(
            ctx_tokens=4096,      # Larger context for quality
            max_tokens=512,       # More output tokens
            temperature=0.7,
            disable_thinking=True,  # Still no thinking for stability
        )

    @staticmethod
    def for_batch_processing() -> "InferenceProfile3GB":
        """Optimized for many documents (4GB available)."""
        return InferenceProfile3GB(
            ctx_tokens=2048,      # Balanced
            max_tokens=256,
            temperature=0.6,
            stream=False,         # No streaming for batch
            disable_thinking=True,
        )

    def to_local_llm_config(self):
        """Convert to nexus_simple.LocalLLMConfig."""
        from nexus_simple import LocalLLMConfig

        return LocalLLMConfig(
            endpoint_url=self.endpoint_url,
            model=self.model,
            ctx_tokens=self.ctx_tokens,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            disable_thinking=self.disable_thinking,
            reasoning_mode=self.reasoning_mode,
            max_retries=self.max_retries,
            timeout_s=self.timeout_s,
        )


@dataclass
class RewriteTask:
    """Single rewrite operation with metrics."""

    text: str
    style: str = "default"
    max_tokens: Optional[int] = None

    # Results (populated after inference)
    output: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    elapsed_ms: float = 0.0
    ttft_ms: float = 0.0
    tps: float = 0.0
    success: bool = False
    error: str = ""

    @property
    def throughput_ok(self) -> bool:
        """Check if throughput meets 10 tok/sec minimum."""
        return self.tps >= 10.0 if self.success else False


class InferenceOptimizer:
    """Utilities for inference optimization under 3GB constraint."""

    @staticmethod
    def estimate_vram_usage(
        context_tokens: int = 2048,
        batch_size: int = 1,
        model_size_gb: float = 2.5,
    ) -> float:
        """Estimate VRAM usage for given config.

        Rough formula:
        - Model: model_size_gb
        - KV cache: ~0.1 MB per token (fp16, batch=1)
        """
        kv_cache_gb = (context_tokens * batch_size * 0.0001) / 1024.0  # MB to GB
        return model_size_gb + kv_cache_gb

    @staticmethod
    def recommend_context_for_memory(
        available_vram_gb: float = 3.0,
        model_size_gb: float = 2.5,
    ) -> int:
        """Recommend max context size for given VRAM."""

        buffer_gb = 0.3  # Safety margin
        available_for_kv = available_vram_gb - model_size_gb - buffer_gb

        # ~100 bytes per token for KV (fp16)
        tokens_possible = int((available_for_kv * 1024.0 * 1024.0 * 1024.0) / 100.0)

        # Round down to nearest 256
        recommended = max(512, (tokens_possible // 256) * 256)
        return min(4096, recommended)  # Cap at 4K

    @staticmethod
    def check_memory_headroom(
        current_usage_gb: float,
        total_available_gb: float = 3.0,
        min_headroom_gb: float = 0.3,
    ) -> bool:
        """Check if memory usage is safe."""
        return (total_available_gb - current_usage_gb) >= min_headroom_gb

    @staticmethod
    def parse_inference_metrics(reply) -> dict:
        """Extract metrics from LocalLLMReply."""
        return {
            "prompt_tokens": reply.prompt_tokens,
            "completion_tokens": reply.completion_tokens,
            "tokens_per_sec": reply.tok_per_sec,
            "ttft_ms": reply.ttft_ms,
            "wall_ms": reply.wall_ms,
        }


class RewritingEngineOptimized:
    """Optimized rewriting engine for 3GB inference."""

    def __init__(
        self,
        profile: Optional[InferenceProfile3GB] = None,
        endpoint_url: str = "http://127.0.0.1:8080",
        enable_memory: bool = True,
        enable_metrics: bool = True,
    ):
        """Initialize rewriting engine.

        Args:
            profile: InferenceProfile3GB config (uses default if None)
            endpoint_url: llama-server endpoint
            enable_memory: Track documents in Nexus memory
            enable_metrics: Collect performance metrics
        """

        from nexus_simple import LocalLLMClient, NexusMemory

        self.profile = profile or InferenceProfile3GB()
        self.profile.endpoint_url = f"{endpoint_url}/v1/chat/completions"

        self.client = LocalLLMClient(self.profile.to_local_llm_config())
        self.memory = NexusMemory() if enable_memory else None
        self.enable_metrics = enable_metrics
        self.metrics: list[RewriteTask] = []

    async def rewrite(
        self,
        text: str,
        style: str = "default",
        system_prompt: Optional[str] = None,
        track_in_memory: bool = True,
    ) -> RewriteTask:
        """Rewrite text with profiling.

        Args:
            text: Text to rewrite
            style: Rewriting style
            system_prompt: Custom system prompt (or None to auto-generate)
            track_in_memory: Store original and rewritten in Nexus memory

        Returns:
            RewriteTask with results and metrics
        """

        task = RewriteTask(text=text, style=style)

        # Generate system prompt if not provided
        if system_prompt is None:
            if style == "default":
                system_prompt = "You are a helpful text rewriter."
            else:
                system_prompt = f"You are a {style} text rewriter. Rewrite the given text in a {style} manner."

        try:
            # Rewrite
            start = time.time()
            reply = self.client.chat(
                system_prompt=system_prompt,
                user_prompt=f"Rewrite:\n{text}",
                stream=False,  # Collect metrics after
                max_tokens=self.profile.max_tokens,
            )
            elapsed = time.time() - start

            # Store results
            task.output = reply.text
            task.tokens_in = reply.prompt_tokens
            task.tokens_out = reply.completion_tokens
            task.elapsed_ms = elapsed * 1000.0
            task.ttft_ms = reply.ttft_ms
            task.tps = reply.tok_per_sec
            task.success = True

            # Track in memory if enabled
            if track_in_memory and self.memory is not None:
                entity_id = f"rewrite_{hash(text)}"
                self.memory.add_fact(
                    entity=entity_id,
                    relation="original",
                    value=text[:300]
                )
                self.memory.add_fact(
                    entity=entity_id,
                    relation=f"rewrite_{style}",
                    value=reply.text[:300]
                )

        except Exception as e:
            task.success = False
            task.error = str(e)

        # Track metrics
        if self.enable_metrics:
            self.metrics.append(task)

        return task

    async def rewrite_batch(
        self,
        texts: list[str],
        style: str = "default",
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> list[RewriteTask]:
        """Rewrite multiple texts.

        Args:
            texts: List of texts to rewrite
            style: Rewriting style (applied to all)
            progress_callback: Called as (current, total)

        Returns:
            List of RewriteTask results
        """

        results = []
        for i, text in enumerate(texts):
            if progress_callback:
                progress_callback(i + 1, len(texts))

            task = await self.rewrite(text, style=style)
            results.append(task)

        return results

    def get_metrics_summary(self) -> dict:
        """Get summary of all rewrite metrics."""

        if not self.metrics:
            return {"count": 0}

        successful = [m for m in self.metrics if m.success]
        failed = [m for m in self.metrics if not m.success]

        if not successful:
            return {
                "count": len(self.metrics),
                "successful": 0,
                "failed": len(failed),
                "error_rate": 1.0,
            }

        avg_tps = sum(m.tps for m in successful) / len(successful)
        avg_ttft = sum(m.ttft_ms for m in successful) / len(successful)
        avg_tokens_out = sum(m.tokens_out for m in successful) / len(successful)

        return {
            "count": len(self.metrics),
            "successful": len(successful),
            "failed": len(failed),
            "error_rate": len(failed) / len(self.metrics),
            "avg_tokens_per_sec": round(avg_tps, 2),
            "avg_ttft_ms": round(avg_ttft, 1),
            "avg_output_tokens": round(avg_tokens_out, 1),
            "meets_10tps_target": avg_tps >= 10.0,
        }

    def print_metrics_report(self) -> None:
        """Print human-readable metrics report."""

        summary = self.get_metrics_summary()

        print("\n" + "=" * 60)
        print("REWRITING ENGINE METRICS (3GB Profile)")
        print("=" * 60)
        print(f"Total tasks: {summary.get('count', 0)}")
        print(f"Successful: {summary.get('successful', 0)}")
        print(f"Failed: {summary.get('failed', 0)}")

        if summary.get('successful', 0) > 0:
            print(f"\nPerformance:")
            tps = summary.get('avg_tokens_per_sec', 0)
            status = "✅ PASS" if tps >= 10.0 else "⚠️  WARN"
            print(f"  {status} Throughput: {tps} tok/sec (target: 10+)")
            print(f"  TTFT: {summary.get('avg_ttft_ms', 0):.0f}ms")
            print(f"  Avg output: {summary.get('avg_output_tokens', 0):.0f} tokens")

        print("=" * 60 + "\n")

    def save_metrics(self, filepath: Path) -> None:
        """Save metrics to JSON file."""

        data = {
            "summary": self.get_metrics_summary(),
            "tasks": [
                {
                    "style": m.style,
                    "tokens_out": m.tokens_out,
                    "tps": m.tps,
                    "ttft_ms": m.ttft_ms,
                    "success": m.success,
                }
                for m in self.metrics
            ]
        }

        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)

    def close(self) -> None:
        """Clean up resources."""
        if self.memory is not None:
            self.memory.close()


# Example usage
async def example_usage():
    """Example: rewrite documents with 3GB optimization."""

    # Create engine with optimized profile
    engine = RewritingEngineOptimized(
        profile=InferenceProfile3GB.for_quality_rewrite(),
        endpoint_url="http://127.0.0.1:8080",
    )

    # Rewrite a single document
    task = await engine.rewrite(
        text="The quick brown fox jumps over the lazy dog.",
        style="formal",
    )
    print(f"Output: {task.output}")
    print(f"Speed: {task.tps:.1f} tok/sec")

    # Batch rewrite
    documents = [
        "Hello world, this is a test.",
        "This is another example text.",
        "More content to rewrite goes here.",
    ]

    results = await engine.rewrite_batch(documents, style="casual")

    # Print report
    engine.print_metrics_report()

    # Save metrics
    engine.save_metrics(Path("rewrite_metrics.json"))

    engine.close()


if __name__ == "__main__":
    # Run example
    asyncio.run(example_usage())
