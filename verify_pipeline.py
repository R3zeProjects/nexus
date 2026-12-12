"""Live test, no weights or renderer fixtures. Start llama-server with --alias local-model."""

import argparse
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from nexus_image import ImageRewriteRequest, ImageRewritingPipeline, attach_nexus_image
from nexus_simple import NexusMemory, RewritingEngine, RewritingEngineConfig
from PIL import Image


async def run(endpoint):
    cfg = RewritingEngineConfig(
        model_endpoint=endpoint,
        temperature=0,
        enable_streaming=True,
        use_nexus_memory=False,
        seed=42,
        max_tokens=96,
    )
    with (
        TemporaryDirectory() as out,
        NexusMemory(embed_provider="hash_offline", use_bpcn=False) as mem,
        RewritingEngine(cfg) as e,
        ImageRewritingPipeline(e) as pipeline,
    ):
        renderer = attach_nexus_image(mem)
        r = await pipeline.render(
            ImageRewriteRequest(
                "Northern lights over a snowy pine lake",
                target_style="watercolor",
                tags=["aurora"],
            ),
            renderer,
            Path(out) / "base.png",
            width=128,
            height=128,
            save_phases=True,
        )
        s = await pipeline.render(
            ImageRewriteRequest("glowing lantern"),
            renderer,
            Path(out) / "lamp.png",
            base_image=r["image"]["image_path"],
            area=(0.25, 0.25, 0.75, 0.75),
            style="cyber_neon",
        )

        def read(item):
            with Image.open(item["image"]["image_path"]) as img:
                return np.asarray(img.convert("RGB"))

        a, b = read(r), read(s)
        delta = np.any(a != b, axis=2)
        region = np.zeros_like(delta)
        region[32:96, 32:96] = True
        data = {
            "renderer": "procedural",
            "base_prompt": r["rewrite"]["rewritten_prompt"],
            "edit_prompt": s["rewrite"]["rewritten_prompt"],
            "shape": list(a.shape),
            "inside_changed": int(np.count_nonzero(delta & region)),
            "outside_changed": int(np.count_nonzero(delta & ~region)),
            "stats": e.get_metrics_summary(),
        }
        print(json.dumps(data, ensure_ascii=False, indent=2))
        if (
            a.shape != (128, 128, 3)
            or data["outside_changed"]
            or not data["inside_changed"]
        ):
            raise RuntimeError(
                "expected an edit inside the selection and exact identity outside"
            )
        if (
            data["stats"]["failed"]
            or not data["stats"]["tokens_out"]
            or data["stats"]["cache_hits"]
        ):
            raise RuntimeError("missing uncached generation metrics")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--endpoint", default="http://127.0.0.1:8080")
    asyncio.run(run(p.parse_args().endpoint))
