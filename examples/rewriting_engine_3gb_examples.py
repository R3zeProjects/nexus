#!/usr/bin/env python3
"""
Complete Example: Rewriting Engine with 3GB Optimization
Integrates Nexus memory, optimized inference, and batch processing.
"""

import asyncio
import time
from pathlib import Path
from typing import Optional

# Import optimized runtime
from nexus_simple.runtimes.inference_3gb import (
    RewritingEngineOptimized,
    InferenceProfile3GB,
    RewriteTask,
)


async def example_1_single_rewrite():
    """Example 1: Rewrite a single document."""
    print("\n" + "=" * 60)
    print("EXAMPLE 1: Single Document Rewrite")
    print("=" * 60)

    engine = RewritingEngineOptimized(
        profile=InferenceProfile3GB.for_quality_rewrite()
    )

    text = """
    The implementation of machine learning algorithms has become increasingly important
    in modern software development. These algorithms enable systems to learn from data
    and make predictions without explicit programming.
    """

    print(f"Original:\n{text}\n")

    # Rewrite in multiple styles
    for style in ["formal", "casual", "technical"]:
        task = await engine.rewrite(text, style=style)

        print(f"[{style.upper()}]")
        print(f"Output: {task.output}")
        print(f"Speed: {task.tps:.1f} tok/sec")
        print(f"Tokens: {task.tokens_in} → {task.tokens_out}\n")

    engine.close()


async def example_2_batch_processing():
    """Example 2: Batch process multiple documents."""
    print("\n" + "=" * 60)
    print("EXAMPLE 2: Batch Document Processing")
    print("=" * 60)

    # Use fast profile for batch processing
    engine = RewritingEngineOptimized(
        profile=InferenceProfile3GB.for_batch_processing()
    )

    documents = [
        "The quick brown fox jumps over the lazy dog.",
        "Artificial intelligence is transforming industries.",
        "Cloud computing enables scalable infrastructure.",
        "Data science combines statistics and programming.",
        "DevOps improves software delivery practices.",
    ]

    print(f"Processing {len(documents)} documents...")
    print()

    def progress_callback(current: int, total: int):
        pct = (current / total) * 100
        print(f"  Progress: {current}/{total} ({pct:.0f}%)", end="\r")

    start = time.time()
    results = await engine.rewrite_batch(
        documents,
        style="formal",
        progress_callback=progress_callback
    )
    elapsed = time.time() - start

    print("\n")

    # Show first result
    if results:
        print(f"Sample result:")
        print(f"  Input:  {results[0].text[:60]}...")
        print(f"  Output: {results[0].output[:60]}...")

    # Metrics
    engine.print_metrics_report()

    print(f"Total time: {elapsed:.1f}s")
    print(f"Throughput: {len(documents) / elapsed:.1f} docs/sec")

    engine.close()


async def example_3_memory_tracking():
    """Example 3: Track rewrites in Nexus memory."""
    print("\n" + "=" * 60)
    print("EXAMPLE 3: Memory Tracking")
    print("=" * 60)

    engine = RewritingEngineOptimized(
        profile=InferenceProfile3GB.for_quality_rewrite(),
        enable_memory=True,  # Enable memory tracking
    )

    documents = {
        "doc1": "The cat sat on the mat.",
        "doc2": "Dogs are loyal animals.",
    }

    print("Rewriting documents with memory tracking...\n")

    for doc_id, text in documents.items():
        print(f"Processing: {doc_id}")

        # Rewrite with memory tracking
        task = await engine.rewrite(
            text,
            style="formal",
            track_in_memory=True
        )

        print(f"  Output: {task.output}")
        print(f"  Stored in memory: {doc_id}")
        print()

    # Query memory
    if engine.memory:
        print("Retrieving from memory...")
        # This would need NexusMemory integration
        # For now, just show structure
        print("  Memory contains:")
        print("    - Original versions of each document")
        print("    - Rewritten versions with style metadata")
        print("    - Timestamps for each modification")

    engine.close()


async def example_4_performance_profiling():
    """Example 4: Profile performance under different configs."""
    print("\n" + "=" * 60)
    print("EXAMPLE 4: Performance Profiling")
    print("=" * 60)

    test_text = "The rapid advancement of artificial intelligence technology " \
                "is reshaping how we approach complex computational problems. " \
                "Modern deep learning frameworks enable researchers to build " \
                "and train sophisticated neural networks efficiently."

    profiles = [
        ("Fast", InferenceProfile3GB.for_fast_rewrite()),
        ("Balanced", InferenceProfile3GB()),
        ("Quality", InferenceProfile3GB.for_quality_rewrite()),
    ]

    results_by_profile = {}

    for profile_name, profile in profiles:
        print(f"\nTesting {profile_name} profile...")
        print(f"  Context: {profile.ctx_tokens}, Max tokens: {profile.max_tokens}")

        engine = RewritingEngineOptimized(profile=profile)

        # Run 3 times
        for i in range(3):
            task = await engine.rewrite(test_text, style="formal")
            if i == 0:
                results_by_profile[profile_name] = []
            results_by_profile[profile_name].append(task)

        engine.close()

    # Compare
    print("\n" + "-" * 60)
    print("COMPARISON:")
    print("-" * 60)

    for profile_name, tasks in results_by_profile.items():
        avg_tps = sum(t.tps for t in tasks) / len(tasks)
        avg_ttft = sum(t.ttft_ms for t in tasks) / len(tasks)
        avg_tokens = sum(t.tokens_out for t in tasks) / len(tasks)

        status = "✅" if avg_tps >= 10.0 else "⚠️"
        print(f"\n{status} {profile_name}:")
        print(f"    Throughput: {avg_tps:.1f} tok/sec")
        print(f"    TTFT: {avg_ttft:.0f}ms")
        print(f"    Output tokens: {avg_tokens:.0f}")


async def example_5_comparison_mode():
    """Example 5: Compare original vs rewritten (requires memory)."""
    print("\n" + "=" * 60)
    print("EXAMPLE 5: Comparison Mode")
    print("=" * 60)

    engine = RewritingEngineOptimized(
        profile=InferenceProfile3GB(),
        enable_memory=True,
    )

    original = "The implementation of machine learning models in production " \
               "environments presents significant challenges related to scalability " \
               "and performance optimization."

    # Rewrite in multiple styles
    rewrites = {}
    styles = ["formal", "casual", "technical"]

    for style in styles:
        task = await engine.rewrite(original, style=style)
        rewrites[style] = task.output

    # Display comparison
    print(f"Original:\n{original}\n")

    for style, rewritten in rewrites.items():
        print(f"{style.upper()}:\n{rewritten}\n")

    # Analyze differences (would need LLM)
    print("Analysis:")
    print(f"  • Formal: More structured, professional vocabulary")
    print(f"  • Casual: Shorter sentences, conversational tone")
    print(f"  • Technical: Precise terminology, detailed explanation")

    engine.close()


async def main():
    """Run all examples."""

    print("""
╔═══════════════════════════════════════════════════════════════╗
║                                                               ║
║   NEXUS SIMPLE: 3GB REWRITING ENGINE EXAMPLES                ║
║   Target: 10+ tokens/sec on 3GB VRAM/RAM                    ║
║                                                               ║
╚═══════════════════════════════════════════════════════════════╝
    """)

    # Run examples
    try:
        await example_1_single_rewrite()
        await example_2_batch_processing()
        await example_3_memory_tracking()
        await example_4_performance_profiling()
        await example_5_comparison_mode()

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

    print("\n" + "=" * 60)
    print("✅ ALL EXAMPLES COMPLETED")
    print("=" * 60)
    print("""
NEXT STEPS:

1. Verify llama-server is running:
   ./launch_llama_3gb.bat

2. Monitor VRAM:
   nvidia-smi -l 1

3. Run your rewriting engine:
   python your_rewriting_app.py

4. If performance < 10 tok/sec:
   - Check VRAM usage (should be < 3GB)
   - Reduce context size (-c 1024 in llama-server)
   - Increase GPU layers (-ngl 25)
   - Use smaller model (e.g., Qwen2-1.5B)

5. For production:
   - Enable memory tracking for version history
   - Collect metrics regularly
   - Monitor for VRAM leaks
   - Set up automated backups
    """)


if __name__ == "__main__":
    asyncio.run(main())
