"""
Full Rewriting Engine - Complete Example & Integration Guide

This example shows how to use the full rewriting engine with:
- Batch processing
- Style variants
- Performance monitoring
- Integration with nexus_simple memory and retrieval
"""

import asyncio
from pathlib import Path
from nexus_simple import RewritingEngine, RewritingEngineConfig


async def example_basic_rewrite():
    """Example 1: Simple rewrite operation."""
    print("=" * 70)
    print("EXAMPLE 1: Basic Rewrite")
    print("=" * 70)

    engine = RewritingEngine()

    text = "yo hey sup what's up bro i was thinking about that thing we talked about yesterday"
    styles = ["formal", "casual", "technical", "creative"]

    for style in styles:
        result = await engine.rewrite(text, style=style)
        print(f"\n[{style.upper()}]")
        print(f"Original:  {text}")
        print(f"Rewritten: {result}")

    engine.print_metrics_report()
    engine.close()


async def example_batch_processing():
    """Example 2: Batch rewriting for multiple documents."""
    print("\n" + "=" * 70)
    print("EXAMPLE 2: Batch Processing")
    print("=" * 70)

    engine = RewritingEngine(
        config=RewritingEngineConfig(
            batch_size=4,
            collect_metrics=True,
        )
    )

    documents = [
        "yo this is some informal text that needs to be more professional",
        "hey guys lets grab some food later today if u want",
        "sup homie wanna catch a movie or something",
        "haha that was so funny i can't believe that happened lol",
    ]

    print(f"\nRewriting {len(documents)} documents to formal style...")
    formal_texts = await engine.rewrite_batch(documents, style="formal")

    for orig, formal in zip(documents, formal_texts):
        print(f"\n[ORIGINAL]  {orig}")
        print(f"[FORMAL]    {formal}")

    engine.print_metrics_report()
    engine.close()


async def example_quality_speed_tradeoff():
    """Example 3: Different quality/speed profiles."""
    print("\n" + "=" * 70)
    print("EXAMPLE 3: Quality vs Speed Trade-offs")
    print("=" * 70)

    text = "so like i was thinking about the whole situation and it's kinda complicated you know?"

    # Fast rewrite (low quality, high speed)
    fast_config = RewritingEngineConfig(
        ctx_tokens=1024,
        max_tokens=128,
        temperature=0.5,
        inference_profile="fast",
    )
    fast_engine = RewritingEngine(config=fast_config)
    fast_result = await fast_engine.rewrite(text, style="formal")
    print(f"\n[FAST MODE]")
    print(f"Original: {text}")
    print(f"Rewritten: {fast_result}")
    fast_engine.print_metrics_report()
    fast_engine.close()

    # Balanced rewrite (medium quality/speed)
    balanced_config = RewritingEngineConfig(
        ctx_tokens=2048,
        max_tokens=256,
        temperature=0.7,
        inference_profile="balanced",
    )
    balanced_engine = RewritingEngine(config=balanced_config)
    balanced_result = await balanced_engine.rewrite(text, style="formal")
    print(f"\n[BALANCED MODE]")
    print(f"Original: {text}")
    print(f"Rewritten: {balanced_result}")
    balanced_engine.print_metrics_report()
    balanced_engine.close()

    # Quality rewrite (high quality, lower speed)
    quality_config = RewritingEngineConfig(
        ctx_tokens=4096,
        max_tokens=512,
        temperature=0.9,
        inference_profile="quality",
    )
    quality_engine = RewritingEngine(config=quality_config)
    quality_result = await quality_engine.rewrite(text, style="formal")
    print(f"\n[QUALITY MODE]")
    print(f"Original: {text}")
    print(f"Rewritten: {quality_result}")
    quality_engine.print_metrics_report()
    quality_engine.close()


async def example_custom_style():
    """Example 4: Custom rewriting style."""
    print("\n" + "=" * 70)
    print("EXAMPLE 4: Custom Styles")
    print("=" * 70)

    engine = RewritingEngine()

    text = "The quick brown fox jumps over the lazy dog"

    custom_styles = [
        ("pirate", "Talk like a pirate from the 1700s. Use nautical terms and 'arr' and 'ye'."),
        ("shakespeare", "Rewrite in Shakespearean English with archaic words and structure."),
        ("children", "Rewrite for a 5-year-old child using simple, fun words."),
    ]

    for style_name, style_desc in custom_styles:
        result = await engine.rewrite(text, style=style_name)
        print(f"\n[{style_name.upper()}]")
        print(f"Original:  {text}")
        print(f"Rewritten: {result}")

    engine.close()


async def example_caching():
    """Example 5: Caching for similar rewrites."""
    print("\n" + "=" * 70)
    print("EXAMPLE 5: Caching (Same rewrites are instant)")
    print("=" * 70)

    engine = RewritingEngine(
        config=RewritingEngineConfig(cache_similar_rewrites=True)
    )

    text = "yo this is some text that needs to be formal"

    # First rewrite (will be generated)
    print("\n[FIRST CALL] - Generated (not cached)")
    result1 = await engine.rewrite(text, style="formal")
    print(f"Result: {result1}")

    # Second rewrite (should be cached)
    print("\n[SECOND CALL] - From cache (instant)")
    result2 = await engine.rewrite(text, style="formal")
    print(f"Result: {result2}")

    # Verify they're the same
    if result1 == result2:
        print("\n✓ Cache hit verified - results are identical")

    engine.print_metrics_report()
    engine.close()


async def main():
    """Run all examples."""
    try:
        await example_basic_rewrite()
        await example_batch_processing()
        await example_quality_speed_tradeoff()
        await example_custom_style()
        await example_caching()

        print("\n" + "=" * 70)
        print("ALL EXAMPLES COMPLETED")
        print("=" * 70)

    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())
