"""Text → visual prompt → explicit renderer. No neural/procedural fallback."""

from __future__ import annotations

import asyncio
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from nexus_simple import RewritingEngine, RewritingEngineConfig

_STYLES = {
    "oil painting": ("oil painting", "textured canvas", "visible brushwork"),
    "photograph": ("photograph", "natural lighting"),
    "digital art": ("digital art", "modern illustration"),
    "watercolor": ("watercolor", "transparent washes", "soft brushwork"),
    "sketch": ("pencil sketch", "line art"),
    "anime": ("anime", "cel shading"),
    "3d render": ("3D render", "physically based lighting"),
    "concept art": ("concept art", "atmospheric depth"),
}
_TAGS = re.compile(
    r"\b(?:portrait|landscape|still life|abstract|character|creature|vehicle|building|"
    r"nature|sci-fi|fantasy|dark|bright|colorful|monochrome|minimalist|realistic|stylized)\b",
    re.IGNORECASE,
)


def _distinct(values):
    seen = set()
    for value in values:
        clean = " ".join(value.split()).strip(", ")
        key = clean.casefold()
        if clean and key not in seen:
            seen.add(key)
            yield clean


@dataclass
class ImageRewriteRequest:
    description: str
    style: str = "default"
    target_style: str | None = None
    tags: list[str] = field(default_factory=list)

    def __post_init__(self):
        if not self.description.strip():
            raise ValueError("description is required")
        if isinstance(self.tags, str):
            raise TypeError("tags must be a sequence of keywords")
        self.tags = list(_distinct(self.tags or ()))
        self.target_style = (self.target_style or "").strip() or None


@dataclass
class ImageRewriteResult:
    original_description: str
    rewritten_description: str
    rewritten_prompt: str
    tags: list[str]
    metadata: dict[str, Any]


class ImageRewritingPipeline:
    def __init__(
        self, rewriting_engine=None, *, concurrency: int = 1, prompt_chars: int = 1600
    ):
        if concurrency < 1 or prompt_chars < 1:
            raise ValueError("concurrency and prompt_chars must be positive")
        self._own_engine = rewriting_engine is None
        self.rewriting_engine = (
            rewriting_engine
            if not self._own_engine
            else RewritingEngine(
                RewritingEngineConfig(
                    max_tokens=256, batch_size=concurrency, use_nexus_memory=False
                )
            )
        )
        self.concurrency = concurrency
        self.prompt_chars = prompt_chars
        self._closed = False

    def _build_image_prompt(self, description, target_style=None, tags=None):
        style = (target_style or "").strip()
        core = list(_distinct([description, style, *(tags or [])]))
        # Never silently cut a required tag, negation, or the user's subject.
        if len(", ".join(core)) > self.prompt_chars:
            raise ValueError(
                "subject, target style and required tags exceed the prompt budget"
            )
        for extra in _STYLES.get(style.casefold(), ()):
            candidate = list(_distinct([*core, extra]))
            if len(", ".join(candidate)) <= self.prompt_chars:
                core = candidate
        return ", ".join(core)

    async def rewrite_image_description(
        self, request: ImageRewriteRequest
    ) -> ImageRewriteResult:
        if self._closed:
            raise RuntimeError("image pipeline is closed")
        engine = self.rewriting_engine
        stats = None
        if hasattr(engine, "rewrite_result"):
            style = engine.config.style_presets.get(request.style, request.style)
            result = await engine.rewrite_result(
                request.description,
                style=request.style,
                track_in_memory=False,
                system_prompt=(
                    "Rewrite as one compact visual description. Keep the subject, number, "
                    "colors, placement, exclusions and lighting. Do not invent objects. "
                    f"{style} Return only the description."
                ),
            )
            text = result.output.strip()
            stats = asdict(result.metrics)
        else:
            text = (
                await engine.rewrite(request.description, style=request.style)
            ).strip()
        if not text:
            raise ValueError("empty description returned by text backend")
        prompt = self._build_image_prompt(text, request.target_style, request.tags)
        tags = list(
            _distinct(
                [*request.tags, *(m.group().casefold() for m in _TAGS.finditer(prompt))]
            )
        )
        return ImageRewriteResult(
            request.description,
            text,
            prompt,
            tags,
            {
                "original_style": request.style,
                "target_visual_style": request.target_style,
                "prompt_length": len(prompt.split()),
                "prompt_chars": len(prompt),
                "enhanced": prompt != request.description.strip(),
                "rewrite_metrics": stats,
                "text_rewriting_quality": None,
            },
        )

    async def rewrite_batch_descriptions(self, requests: list[ImageRewriteRequest]):
        out = [None] * len(requests)
        queue = iter(enumerate(requests))

        async def worker():
            for i, request in queue:
                out[i] = await self.rewrite_image_description(request)

        tasks = [
            asyncio.create_task(worker())
            for _ in range(min(len(out), self.concurrency))
        ]
        try:
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        return out

    async def render(
        self,
        request: ImageRewriteRequest,
        renderer,
        output: str | Path,
        *,
        base_image=None,
        area=None,
        mask=None,
        **options,
    ) -> dict:
        """Run an explicit NexusImage facade or a procedural NexusImageExtension."""
        if base_image is None and (area is not None or mask is not None):
            raise ValueError("an edit requires base_image")
        if area is not None and mask is not None:
            raise ValueError("choose a mask or an area, not both")
        if base_image is not None and area is None and mask is None:
            raise ValueError("a local edit requires area or mask")
        path = Path(output)
        if path.suffix.casefold() != ".png":
            raise ValueError("use PNG for lossless image continuity")
        rewrite = await self.rewrite_image_description(request)
        prompt = rewrite.rewritten_prompt
        if hasattr(renderer, "draw"):
            if base_image is None:
                result = await asyncio.to_thread(renderer.draw, prompt, path, **options)
            else:
                result = await asyncio.to_thread(
                    renderer.edit,
                    base_image,
                    prompt,
                    path,
                    area=area,
                    mask=mask,
                    **options,
                )
        else:
            # NexusMemory-bound extensions own the active anchor and its database.
            kwargs = dict(output_dir=path.parent, stem=path.stem, **options)
            if base_image is None:
                result = await asyncio.to_thread(
                    renderer.generate_image, prompt, use_llm=False, **kwargs
                )
            else:
                result = await asyncio.to_thread(
                    renderer.edit_region,
                    base_image,
                    prompt=prompt,
                    mask=mask,
                    bbox=area,
                    **kwargs,
                )
        return {"rewrite": asdict(rewrite), "image": result}

    def close(self):
        if self._own_engine and not self._closed:
            self.rewriting_engine.close()
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
