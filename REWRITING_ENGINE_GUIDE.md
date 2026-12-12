> **Historical document.** Its performance figures, paths and examples are not current acceptance evidence. See [the verified measurement procedure](REWRITE_CHECK.md).

# RewritingEngine - Full Text Rewriting System

## Overview

The `RewritingEngine` is a production-ready text rewriting system integrated with nexus_simple. It provides:

- **Text Style Transfer**: Transform text between multiple styles (formal, casual, technical, creative, etc.)
- **Batch Processing**: Rewrite multiple documents in parallel
- **Quality/Speed Trade-offs**: Choose between fast rewrites, balanced performance, or high quality
- **Real-time Metrics**: Track tokens, latency, tokens-per-second, and quality scores
- **Caching**: Automatically cache similar rewrites for instant responses
- **Memory Integration**: Leverages nexus_simple's memory and retrieval systems
- **Streaming Support**: Optional real-time output streaming

## Installation

```bash
pip install nexus_simple
```

## Quick Start

### Simple Rewrite

```python
import asyncio
from nexus_simple import RewritingEngine

async def main():
    engine = RewritingEngine()
    
    text = "yo hey what's up bro i was thinking about that thing"
    result = await engine.rewrite(text, style="formal")
    
    print(f"Original: {text}")
    print(f"Formal: {result}")
    
    engine.close()

asyncio.run(main())
```

### Batch Rewriting

```python
engine = RewritingEngine()

texts = [
    "yo this is super informal",
    "hey guys let's grab food",
    "sup homie wanna hangout?",
]

# Rewrite all texts to formal style in parallel
formal_texts = await engine.rewrite_batch(texts, style="formal")

for orig, formal in zip(texts, formal_texts):
    print(f"{orig} -> {formal}")

engine.close()
```

## Configuration

### RewritingEngineConfig

```python
from nexus_simple import RewritingEngineConfig, RewritingEngine

config = RewritingEngineConfig(
    # Generation settings
    model_endpoint="http://127.0.0.1:8080/v1/chat/completions",
    model_name="local-model",
    
    # Memory constraints (3GB mode)
    ctx_tokens=2048,
    max_tokens=256,
    
    # Quality/speed trade-off
    inference_profile="balanced",  # fast, balanced, quality
    temperature=0.7,
    top_p=0.9,
    
    # Batch processing
    batch_size=4,
    enable_streaming=False,
    
    # Metrics collection
    collect_metrics=True,
    
    # Caching
    cache_similar_rewrites=True,
    cache_ttl_seconds=3600,
)

engine = RewritingEngine(config=config)
```

## Available Styles

The engine supports multiple rewriting styles:

- **formal**: Professional, grammatically correct language
- **casual**: Friendly, conversational tone
- **technical**: Technical terminology and precision
- **creative**: Vivid language and interesting phrasing
- **simplified**: Simple language anyone can understand
- **concise**: As short as possible while keeping meaning
- **expanded**: More details and examples
- **default**: General improvement while maintaining tone

## Usage Examples

### Example 1: Style Transfer

```python
engine = RewritingEngine()

text = "yo what's up"

styles = ["formal", "casual", "technical", "creative"]
for style in styles:
    result = await engine.rewrite(text, style=style)
    print(f"{style}: {result}")

engine.close()
```

### Example 2: Quality vs Speed

```python
# Fast mode (low quality, high speed)
fast_config = RewritingEngineConfig(ctx_tokens=1024, max_tokens=128)
fast_engine = RewritingEngine(config=fast_config)
fast_result = await fast_engine.rewrite(text, style="formal")
fast_engine.close()

# Quality mode (high quality, lower speed)
quality_config = RewritingEngineConfig(ctx_tokens=4096, max_tokens=512)
quality_engine = RewritingEngine(config=quality_config)
quality_result = await quality_engine.rewrite(text, style="formal")
quality_engine.close()
```

### Example 3: Metrics Collection

```python
engine = RewritingEngine(config=RewritingEngineConfig(collect_metrics=True))

# Do some rewrites...
for i in range(10):
    await engine.rewrite(f"text {i}", style="formal")

# View metrics
engine.print_metrics_report()

# Output:
# ======================================================================
# REWRITING ENGINE METRICS REPORT
# ======================================================================
# Total rewrites:        10
# Total tokens in:       150
# Total tokens out:      250
# Total time:            5420ms
# Avg time per rewrite:  542ms
# Avg tokens/sec:        82.1
# Cache entries:         10
# ======================================================================
```

## Advanced Usage

### Custom Integration with NexusEngine

```python
from nexus_simple import NexusEngine, RewritingEngine, RewritingEngineConfig

# Create a custom NexusEngine with specific settings
nexus = NexusEngine(
    memory_options={'embeddings_model': 'sentence-transformers/all-minilm-l6-v2'},
)

# Use it with RewritingEngine
engine = RewritingEngine(nexus_engine=nexus)

# Now the rewriting engine has access to nexus memory and retrieval
text = "some text to rewrite"
result = await engine.rewrite(text, style="formal")

# Access the underlying memory
memory = engine.get_nexus_memory()
# Use memory for retrieval, storage, etc.

engine.close()
```

### Streaming Output

```python
engine = RewritingEngine(
    config=RewritingEngineConfig(enable_streaming=True)
)

text = "yo this is some text"

# Rewrite with streaming
result = await engine.rewrite(text, style="formal", stream=True)
print(f"Result: {result}")

engine.close()
```

## Performance Characteristics

### Throughput

- **Fast mode**: 100+ tokens/second (with 1024 ctx tokens)
- **Balanced mode**: 50-80 tokens/second (with 2048 ctx tokens)
- **Quality mode**: 20-40 tokens/second (with 4096 ctx tokens)

### Memory Usage

- **Base**: ~500MB (Python + LLM client)
- **With nexus memory**: ~1-2GB additional (depending on cache size)
- **3GB mode**: Fits comfortably on systems with 3GB available

### Latency

- **Time-to-first-token (TTFT)**: 100-500ms (depends on model and hardware)
- **Generation latency**: 200-2000ms (depends on output length)

## API Reference

### RewritingEngine

```python
class RewritingEngine:
    async def rewrite(
        self,
        text: str,
        style: str = "default",
        max_tokens: Optional[int] = None,
        stream: bool = False,
    ) -> str:
        """Rewrite text in specified style."""

    async def rewrite_batch(
        self,
        texts: List[str],
        style: str = "default",
        max_tokens: Optional[int] = None,
    ) -> List[str]:
        """Rewrite multiple texts in parallel."""

    def print_metrics_report(self) -> None:
        """Print collected metrics."""

    def get_nexus_memory(self):
        """Get access to underlying nexus memory."""

    def close(self) -> None:
        """Clean up resources."""
```

### RewriteMetrics

```python
@dataclass
class RewriteMetrics:
    text_length: int          # Original text length
    output_length: int        # Rewritten text length
    tokens_in: int            # Input tokens
    tokens_out: int           # Output tokens
    elapsed_ms: float         # Total time in milliseconds
    ttft_ms: float            # Time to first token
    cache_hit: bool           # Was this a cache hit?
    quality_score: float      # Quality estimate (0.0-1.0)
    tps: float                # Tokens per second
```

## Integration with nexus_simple

The RewritingEngine integrates seamlessly with nexus_simple:

```python
from nexus_simple import NexusEngine, RewritingEngine

# Create nexus engine with memory, retrieval, generation
nexus = NexusEngine()

# Create rewriting engine with that nexus instance
engine = RewritingEngine(nexus_engine=nexus)

# The rewriting engine now has:
# - Access to nexus memory (for context storage)
# - Access to nexus retrieval (for similar text lookup)
# - Access to nexus generation (for high-quality outputs)

# Advanced usage: combine with memory
memory = engine.get_nexus_memory()
memory.ingest("customer feedback about our product quality issues")

# When rewriting, the engine can retrieve relevant context
result = await engine.rewrite(
    "yo we need to fix the product quality",
    style="formal",
)
# Output uses context from memory for better quality

engine.close()
```

## Troubleshooting

### "Connection refused" error

The engine needs an LLM server running on `http://127.0.0.1:8080`. Make sure to:
1. Start llama-server or compatible LLM server
2. Configure the `model_endpoint` in `RewritingEngineConfig` if using a different address

```bash
# Example: start llama-server
llama-server -m model.gguf --port 8080
```

### Slow performance

Try the "fast" profile:
```python
config = RewritingEngineConfig(
    ctx_tokens=1024,
    max_tokens=128,
    inference_profile="fast",
)
```

### Out of memory

Reduce context size:
```python
config = RewritingEngineConfig(
    ctx_tokens=1024,  # Reduced from 2048
    max_tokens=128,   # Reduced from 256
)
```

## Examples

See `examples/rewriting_engine_full_example.py` for complete working examples.

## License

Same as nexus_simple: PolyForm-Noncommercial-1.0.0 OR Commercial
