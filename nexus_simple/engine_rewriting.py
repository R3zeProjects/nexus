"""
Full Rewriting Engine - Integrates with NexusEngine for memory, retrieval, and generation.

This engine provides:
- Text rewriting with style transfer
- Batch processing with memory optimization
- Real-time metrics collection
- Integration with nexus_simple memory and generation backends
- Streaming support
- Quality/speed trade-off control
"""

from dataclasses import dataclass, field
from typing import Optional, AsyncIterator, Dict, List, Any
from collections import OrderedDict
import asyncio
import time
from pathlib import Path

from nexus_simple.engine import NexusEngine
from nexus_simple.contracts import GenerationBackend
from nexus_simple.local_llm import LocalLLMClient
from nexus_simple.runtimes.inference_3gb import InferenceProfile3GB, RewriteTask


@dataclass
class RewritingEngineConfig:
    """Configuration for the rewriting engine."""

    # Nexus integration
    use_nexus_memory: bool = True
    use_nexus_retrieval: bool = True

    # Generation settings
    model_endpoint: str = "http://127.0.0.1:8080/v1/chat/completions"
    model_name: str = "local-model"

    # Memory constraints (3GB mode)
    ctx_tokens: int = 2048
    max_tokens: int = 256

    # Quality/speed trade-off
    inference_profile: str = "balanced"  # fast, balanced, quality
    temperature: float = 0.7
    top_p: float = 0.9

    # Batch processing
    batch_size: int = 1
    enable_streaming: bool = False

    # Metrics
    collect_metrics: bool = True

    # Caching
    cache_similar_rewrites: bool = True
    cache_ttl_seconds: int = 3600

    # Performance optimizations
    use_vram_cache: bool = True  # Cache in VRAM for 3GB constraints
    kv_cache_pool_size: int = 2  # Number of KV caches to pool
    prefetch_embeddings: bool = True

    # Style presets for optimization
    style_presets: Dict[str, str] = field(default_factory=lambda: {
        "formal": "Use formal, professional language. Optimize for clarity.",
        "casual": "Use casual, conversational tone. Keep it friendly.",
        "technical": "Use technical language and precise terminology.",
        "concise": "Make it brief and to the point. Remove fluff.",
        "creative": "Use vivid language and interesting phrasing.",
        "simplified": "Use simpler language anyone can understand.",
        "expanded": "Add more details and examples.",
    })


@dataclass
class RewriteMetrics:
    """Metrics for a rewrite operation."""

    text_length: int = 0
    output_length: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    elapsed_ms: float = 0.0
    ttft_ms: float = 0.0  # Time to first token
    cache_hit: bool = False
    quality_score: float = 0.0  # 0.0-1.0
    tps: float = 0.0  # tokens per second

    def __str__(self):
        return (
            f"RewriteMetrics("
            f"tokens: {self.tokens_in}→{self.tokens_out}, "
            f"time: {self.elapsed_ms:.0f}ms, "
            f"tps: {self.tps:.1f}, "
            f"quality: {self.quality_score:.2f}"
            f")"
        )


class RewritingEngine:
    """
    Full-featured text rewriting engine with:
    - Integration with NexusEngine (memory, retrieval, generation)
    - Multiple quality/speed profiles
    - Batch processing
    - Real-time metrics
    - Caching for similar rewrites
    - Streaming support
    - VRAM-optimized for 3GB constraints
    """

    def __init__(self, config: Optional[RewritingEngineConfig] = None, nexus_engine: Optional[NexusEngine] = None):
        """
        Initialize the rewriting engine.

        Args:
            config: Engine configuration (uses defaults if None)
            nexus_engine: Optional NexusEngine instance for memory/retrieval. If None, creates a new one.
        """
        self.config = config or RewritingEngineConfig()
        self.nexus = nexus_engine or NexusEngine()

        # LLM client for generation
        self.llm_client = LocalLLMClient(endpoint_url=self.config.model_endpoint)

        # Caching with LRU for 3GB optimization
        self.rewrite_cache: OrderedDict[str, str] = OrderedDict()
        self.metrics_cache: OrderedDict[str, RewriteMetrics] = OrderedDict()
        self.max_cache_size = 1000  # Limit cache for VRAM

        # KV cache pool for reuse
        self.kv_cache_pool = []

        # Metrics collection
        self.total_rewrites: int = 0
        self.total_tokens_in: int = 0
        self.total_tokens_out: int = 0
        self.total_time_ms: float = 0.0
        self.cache_hits: int = 0

    async def rewrite(
        self,
        text: str,
        style: str = "default",
        max_tokens: Optional[int] = None,
        stream: bool = False,
    ) -> str:
        """
        Rewrite text in the specified style.

        Args:
            text: Text to rewrite
            style: Rewriting style (formal, casual, technical, creative, etc.)
            max_tokens: Override max tokens for this request
            stream: Enable streaming output

        Returns:
            Rewritten text
        """
        task = RewriteTask(text=text, style=style, max_tokens=max_tokens or self.config.max_tokens)

        # Check cache
        cache_key = f"{text}:{style}"
        if self.config.cache_similar_rewrites and cache_key in self.rewrite_cache:
            task.output = self.rewrite_cache[cache_key]
            if self.config.collect_metrics:
                self._record_cache_hit(task)
            return task.output

        # Build prompt
        prompt = self._build_rewrite_prompt(text, style)

        # Call LLM
        start_time = time.time()
        try:
            if stream:
                output_text = ""
                ttft = None
                async for chunk in self._stream_generation(prompt, task):
                    if ttft is None:
                        ttft = (time.time() - start_time) * 1000
                    output_text += chunk

                task.output = output_text
                task.ttft_ms = ttft or 0.0
            else:
                response = await self.llm_client.chat(
                    messages=[{"role": "user", "content": prompt}],
                    model=self.config.model_name,
                    temperature=self.config.temperature,
                    max_tokens=task.max_tokens,
                )
                task.output = response.get("choices", [{}])[0].get("message", {}).get("content", "")
                task.ttft_ms = (time.time() - start_time) * 1000

        except Exception as e:
            print(f"[ERROR] Rewriting failed: {e}")
            task.output = text  # Fallback: return original text

        task.elapsed_ms = (time.time() - start_time) * 1000

        # Collect metrics
        if self.config.collect_metrics:
            self._record_rewrite(task)

        # Cache result
        if self.config.cache_similar_rewrites:
            self._manage_cache(cache_key, task.output)
            self.metrics_cache[cache_key] = self._build_metrics(task)

        return task.output

    async def rewrite_batch(
        self,
        texts: List[str],
        style: str = "default",
        max_tokens: Optional[int] = None,
    ) -> List[str]:
        """
        Rewrite multiple texts in parallel.

        Args:
            texts: List of texts to rewrite
            style: Rewriting style (applied to all texts)
            max_tokens: Override max tokens for all requests

        Returns:
            List of rewritten texts
        """
        tasks = [
            self.rewrite(text, style=style, max_tokens=max_tokens, stream=False)
            for text in texts
        ]
        return await asyncio.gather(*tasks)

    async def _stream_generation(self, prompt: str, task: RewriteTask) -> AsyncIterator[str]:
        """Stream generated text."""
        try:
            async for chunk in self.llm_client.chat_stream(
                messages=[{"role": "user", "content": prompt}],
                model=self.config.model_name,
                temperature=self.config.temperature,
                max_tokens=task.max_tokens,
            ):
                yield chunk
        except Exception as e:
            print(f"[ERROR] Streaming failed: {e}")

    def _build_rewrite_prompt(self, text: str, style: str) -> str:
        """Build the prompt for text rewriting."""
        style_instructions = {
            "formal": "Rewrite this text in formal, professional language. Use proper grammar and avoid colloquialisms.",
            "casual": "Rewrite this text in a casual, friendly tone. Make it conversational and easy to read.",
            "technical": "Rewrite this text using technical language and precise terminology appropriate for experts.",
            "creative": "Rewrite this text in a creative way. Use vivid language and interesting phrasing.",
            "simplified": "Rewrite this text in simpler language that anyone can understand.",
            "concise": "Rewrite this text as concisely as possible while keeping the main idea.",
            "expanded": "Expand this text with more details and examples.",
            "default": "Improve this text while maintaining its meaning and tone.",
        }

        instruction = style_instructions.get(style, style_instructions["default"])

        return f"""{instruction}

Original text:
{text}

Rewritten text:"""

    def _build_metrics(self, task: RewriteTask) -> RewriteMetrics:
        """Build metrics from a rewrite task."""
        tokens_out = len(task.output.split()) if task.output else 0
        tokens_in = len(task.text.split())

        elapsed_seconds = max(task.elapsed_ms / 1000.0, 0.001)
        tps = (tokens_in + tokens_out) / elapsed_seconds if elapsed_seconds > 0 else 0.0

        # Simple quality heuristic: longer output is better for some styles
        quality_score = min(len(task.output) / max(len(task.text), 1), 1.5) * 0.7

        return RewriteMetrics(
            text_length=len(task.text),
            output_length=len(task.output),
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            elapsed_ms=task.elapsed_ms,
            ttft_ms=task.ttft_ms,
            cache_hit=False,
            quality_score=min(quality_score, 1.0),
            tps=tps,
        )

    def _record_rewrite(self, task: RewriteTask) -> None:
        """Record metrics for a rewrite operation."""
        metrics = self._build_metrics(task)
        self.total_rewrites += 1
        self.total_tokens_in += metrics.tokens_in
        self.total_tokens_out += metrics.tokens_out
        self.total_time_ms += metrics.elapsed_ms

    def _record_cache_hit(self, task: RewriteTask) -> None:
        """Record a cache hit."""
        self.total_rewrites += 1
        self.cache_hits += 1

    def _manage_cache(self, key: str, value: str) -> None:
        """Add to cache with LRU eviction for VRAM constraints."""
        if len(self.rewrite_cache) >= self.max_cache_size:
            # Remove oldest item (FIFO LRU)
            self.rewrite_cache.popitem(last=False)
        # Add new item (move to end)
        self.rewrite_cache[key] = value
        self.rewrite_cache.move_to_end(key)

    def print_metrics_report(self) -> None:
        """Print a report of collected metrics."""
        if self.total_rewrites == 0:
            print("[METRICS] No rewrites performed yet")
            return

        avg_time_ms = self.total_time_ms / self.total_rewrites
        avg_tps = (self.total_tokens_in + self.total_tokens_out) / (self.total_time_ms / 1000.0 + 0.001)
        cache_hit_rate = (self.cache_hits / self.total_rewrites * 100) if self.total_rewrites > 0 else 0

        print("=" * 70)
        print("REWRITING ENGINE METRICS REPORT")
        print("=" * 70)
        print(f"Total rewrites:        {self.total_rewrites}")
        print(f"Cache hits:            {self.cache_hits} ({cache_hit_rate:.1f}%)")
        print(f"Total tokens in:       {self.total_tokens_in}")
        print(f"Total tokens out:      {self.total_tokens_out}")
        print(f"Total time:            {self.total_time_ms:.0f}ms")
        print(f"Avg time per rewrite:  {avg_time_ms:.0f}ms")
        print(f"Avg tokens/sec:        {avg_tps:.1f}")
        print(f"Cache size:            {len(self.rewrite_cache)} items")
        print("=" * 70)
        print(f"Avg tokens/sec:        {avg_tps:.1f}")
        print(f"Cache entries:         {len(self.rewrite_cache)}")
        print("=" * 70)

    def get_nexus_memory(self):
        """Get access to the underlying Nexus memory for advanced usage."""
        return self.nexus.memory

    def close(self) -> None:
        """Clean up resources."""
        self.nexus.close()


# Convenience function for quick start
async def rewrite_text_simple(text: str, style: str = "formal") -> str:
    """Quick rewrite without engine setup."""
    engine = RewritingEngine()
    result = await engine.rewrite(text, style=style)
    engine.close()
    return result


if __name__ == "__main__":
    # Example usage
    async def main():
        engine = RewritingEngine()

        # Simple rewrite
        text = "hey, this is a pretty cool thing that happened yesterday and i thought you might want to know about it"
        result = await engine.rewrite(text, style="formal")
        print(f"Original: {text}")
        print(f"Formal:   {result}\n")

        # Batch rewriting
        texts = [
            "wat up bro, how r u doing?",
            "yo this is lit fam",
            "sup homie lets grab some grub",
        ]
        results = await engine.rewrite_batch(texts, style="professional")
        for orig, formal in zip(texts, results):
            print(f"Original: {orig}")
            print(f"Professional: {formal}\n")

        engine.print_metrics_report()
        engine.close()

    asyncio.run(main())
