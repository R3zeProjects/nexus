"""Image Studio Engine — nexus-image v0.5.0 Z-Image-Turbo + Inpaint/Filter/Procedural Studio."""

from __future__ import annotations

import base64
import hashlib
import io
import math
import time
from threading import RLock
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..config import StudioConfig
from .asset_store import AssetStore


# Heavy sessions are process-wide. Keep selection, eviction and use together.
_IMAGE_LEASE = RLock()


class ImageStudioEngine:
    """Connects nexus-image v0.3.0 (Z-Image-Turbo) + interactive mask editing & filters."""

    MODES = [
        "photo", "portrait", "cinema", "anime", "concept",
        "product", "sketch", "detail_swap", "relight",
        "style_transfer", "upscale_refine", "default",
    ]
    SPECS = [
        "nano", "ultra", "ultra:hq", "fp8", "max_speed", "eco", "eco:hq",
        "titan_120b", "titan_ternary5", "zero", "auto",
    ]
    GRADES = ["none", "photoreal_film", "cinematic_teal_orange", "noir_bw", "warm_golden", "cyberpunk_neon"]

    def __init__(self, cfg: StudioConfig, assets: AssetStore, registry=None) -> None:
        self.cfg = cfg
        self.assets = assets
        self.registry = registry
        self._nexus_instances: Dict[Tuple[Path, str, str, Optional[float], Optional[float]], Any] = {}

    def _model_dir(self, tool: str) -> str:
        if self.registry is not None:
            m = self.registry.require(tool)  # raises ModelRequiredError when missing/unsuitable
            return m.path if m else self.cfg.image_model_dir
        return self.cfg.image_model_dir

    def _resolve_auto_spec(self, spec: str) -> str:
        if (spec or "").strip().lower() != "auto":
            return spec
        try:
            import torch
            if torch.cuda.is_available():
                free_gb = torch.cuda.mem_get_info(0)[0] / (1024 ** 3)
                # v0.5.3: Always preserve >= 2.0 GB free VRAM headroom
                if free_gb >= 11.0:
                    return "fp8"
                if free_gb >= 6.5:
                    return "ultra"
                return "nano"
        except Exception:
            pass
        return "ultra"

    def _get_nexus_image(
        self, spec: str, mode: str, max_vram_gb: Optional[float], max_ram_gb: Optional[float], model_dir: str = ""
    ):
        model_dir = model_dir or self.cfg.image_model_dir
        if not model_dir or not Path(model_dir).is_dir():
            return None
        model_dir = Path(model_dir).expanduser().resolve()
        eff_spec = self._resolve_auto_spec(spec)
        key = (model_dir, eff_spec, mode, max_vram_gb, max_ram_gb)
        if key in self._nexus_instances:
            return self._nexus_instances[key]
        if self._nexus_instances:
            from nexus_image.z_image_backend import release_heavy_zimage_session

            release_heavy_zimage_session()
            self._nexus_instances.clear()
        from nexus_image import NexusImage

        kwargs: Dict[str, Any] = {"spec": eff_spec, "mode": mode, "model_dir": model_dir}
        if max_vram_gb is not None and float(max_vram_gb) > 0:
            kwargs["max_vram_gb"] = float(max_vram_gb)
        if max_ram_gb is not None and float(max_ram_gb) > 0:
            kwargs["max_ram_gb"] = float(max_ram_gb)
        inst = NexusImage(**kwargs)
        self._nexus_instances[key] = inst
        return inst

    def cache_stats(self) -> Dict[str, Any]:
        try:
            from nexus_image import NexusImage

            return NexusImage.cache_stats()
        except Exception as exc:
            return {"count": 0, "total_gb": 0.0, "files": [], "note": str(exc)}

    def prune_cache(self, keep_latest: int = 2) -> Dict[str, Any]:
        try:
            from nexus_image import NexusImage

            return NexusImage.prune_cache(keep_latest=int(keep_latest))
        except Exception as exc:
            return {"removed": [], "freed_gb": 0.0, "error": str(exc)}

    # --- Generation -----------------------------------------------------------

    def generate(self, params: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        prompt = (params.get("prompt") or "Cyberpunk neon city street at dusk").strip()
        spec = params.get("spec") or self.cfg.image_spec
        mode = params.get("mode") or self.cfg.image_mode
        width = max(256, min(1536, int(params.get("width", 768))))
        height = max(256, min(1536, int(params.get("height", 768))))
        seed = int(params.get("seed", int(time.time()) % 100000))
        steps = params.get("steps")
        detail_enhance = float(params.get("detail_enhance", 0.2))
        grade = params.get("grade") or "none"
        raw_vram = params.get("max_vram_gb", self.cfg.max_vram_gb)
        raw_ram = params.get("max_ram_gb", self.cfg.max_ram_gb)
        max_vram = None if raw_vram in (None, "", 0, "0", "auto") else float(raw_vram)
        max_ram = None if raw_ram in (None, "", 0, "0", "auto") else float(raw_ram)
        use_procedural = bool(params.get("procedural_only", False))
        ref_ids = params.get("refs") or []
        ref_paths = [
            str(p) for rid in ref_ids if (p := self.assets.resolve_path(rid)) is not None
        ]

        out_path = self.assets.new_path("image", "png", prefix=f"img_{mode}")
        engine_used = "procedural"
        extra_meta: Dict[str, Any] = {}

        model_dir = None
        if not use_procedural:
            req_model = self.registry.require("image.generate") if self.registry else None
            if req_model is not None and req_model.backend == "cloud-openai-api":
                self._generate_cloud_image(prompt, out_path, width, height)
                engine_used = f"cloud:{self.cfg.cloud_image_model}"
            else:
                model_dir = req_model.path if req_model else self.cfg.image_model_dir
        if model_dir is not None:
            with _IMAGE_LEASE:
                nx = self._get_nexus_image(spec, mode, max_vram, max_ram, model_dir)
                if nx is None:
                    raise RuntimeError(f"nexus-image could not open Z-Image-Turbo at {model_dir}")
                kwargs: Dict[str, Any] = {
                    "size": (width, height),
                    "seed": seed,
                    "detail_enhance": detail_enhance,
                }
                if steps:
                    kwargs["steps"] = int(steps)
                if grade and grade != "none":
                    kwargs["grade"] = grade
                if ref_paths:
                    kwargs["refs"] = ref_paths
                res = nx.draw(prompt, str(out_path), **kwargs)
            engine_used = f"nexus-image:{spec}"
            if isinstance(res, dict):
                extra_meta = {
                    k: v for k, v in res.items()
                    if isinstance(v, (int, float, str, bool))
                }

        if not out_path.exists():
            if not use_procedural:
                raise RuntimeError("nexus-image finished without writing an image")
            self._render_procedural(out_path, prompt, width, height, seed, mode, grade)
            engine_used = "draft-procedural (no model)"

        elapsed = round(time.perf_counter() - t0, 2)
        asset = self.assets.register(
            kind="image",
            path=out_path,
            title=prompt[:44],
            prompt=prompt,
            meta={
                "width": width,
                "height": height,
                "seed": seed,
                "spec": spec,
                "mode": mode,
                "grade": grade,
                "engine": engine_used,
                "elapsed_s": elapsed,
                **extra_meta,
            },
        )
        return {"ok": True, "asset": asset}

    # --- Inpaint / Region Edit / Filter Adjust --------------------------------

    def edit_image(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Supports mask inpainting (via nexus-image or PIL blend) + non-destructive filters."""
        t0 = time.perf_counter()
        asset_id = params.get("asset_id") or ""
        src_path = self.assets.resolve_path(asset_id)
        if not src_path:
            raise FileNotFoundError("Source image asset not found")

        prompt = (params.get("prompt") or "").strip()
        area = params.get("area")  # [l, t, r, b] normalized
        mask_b64 = params.get("mask_data_url") or ""
        filters = params.get("filters") or {}
        spec = params.get("spec") or self.cfg.image_spec
        mode = params.get("mode") or "detail_swap"
        raw_vram = params.get("max_vram_gb", self.cfg.max_vram_gb)
        raw_ram = params.get("max_ram_gb", self.cfg.max_ram_gb)
        max_vram = None if raw_vram in (None, "", 0, "0", "auto") else float(raw_vram)
        max_ram = None if raw_ram in (None, "", 0, "0", "auto") else float(raw_ram)

        out_path = self.assets.new_path("image", "png", prefix="edit")
        engine_used = "pil-editor"
        mask_leakage = 0.0

        # A text prompt means a neural edit -> requires Z-Image-Turbo via nexus-image
        if prompt:
            model_dir = self._model_dir("image.inpaint")
            kwargs: Dict[str, Any] = {"mode": mode}
            if area and len(area) == 4:
                kwargs["area"] = tuple(float(x) for x in area)
            if mask_b64 and "," in mask_b64:
                mask_path = self.assets.new_path("upload", "png", prefix="mask")
                from PIL import Image

                painted = Image.open(io.BytesIO(base64.b64decode(mask_b64.split(",", 1)[1]))).convert("RGBA")
                painted.getchannel("A").point(lambda a: 255 if a > 20 else 0).save(mask_path)  # white = edit
                kwargs["mask"] = str(mask_path)
            with _IMAGE_LEASE:
                nx = self._get_nexus_image(spec, mode, max_vram, max_ram, model_dir)
                if nx is None:
                    raise RuntimeError(f"nexus-image could not open Z-Image-Turbo at {model_dir}")
                nx.edit(str(src_path), prompt, str(out_path), **kwargs)
            engine_used = f"nexus-image-edit:{spec}"
            if filters and out_path.exists():
                self._apply_pil_edits(out_path, out_path, filters, "", "")

        if not out_path.exists():
            self._apply_pil_edits(src_path, out_path, filters, mask_b64, prompt)

        # Deterministic lossless mask compositing: I_out = M * I_edit + (1 - M) * I_orig (Section 16)
        if mask_b64 and "," in mask_b64 and out_path.exists():
            mask_leakage = self._enforce_lossless_mask(src_path, out_path, mask_b64)

        asset = self.assets.register(
            kind="image",
            path=out_path,
            title=f"Edit: {prompt[:36]}" if prompt else f"Edited {src_path.stem}",
            prompt=prompt,
            meta={
                "source_id": asset_id,
                "engine": engine_used,
                "filters": filters,
                "mask_leakage": mask_leakage,
                "elapsed_s": round(time.perf_counter() - t0, 2),
            },
        )
        return {"ok": True, "asset": asset}

    def _enforce_lossless_mask(self, src_path: Path, out_path: Path, mask_b64: str) -> float:
        """Strictly preserve unmasked pixels: I_out = M * I_edit + (1 - M) * I_orig (zero drift)."""
        import numpy as np
        from PIL import Image

        orig = Image.open(src_path).convert("RGB")
        edited = Image.open(out_path).convert("RGB").resize(orig.size, Image.Resampling.LANCZOS)
        painted = Image.open(io.BytesIO(base64.b64decode(mask_b64.split(",", 1)[1]))).convert("RGBA")
        alpha = painted.getchannel("A").resize(orig.size, Image.Resampling.NEAREST)
        bin_mask = np.array(alpha, dtype=np.uint8) > 20

        a_orig = np.array(orig, dtype=np.uint8)
        a_edit = np.array(edited, dtype=np.uint8)
        comp = np.where(bin_mask[..., None], a_edit, a_orig)
        Image.fromarray(comp, mode="RGB").save(out_path, format="PNG")

        unmasked = ~bin_mask
        if not np.any(unmasked):
            return 0.0
        return float(np.abs(comp[unmasked].astype(np.float32) - a_orig[unmasked].astype(np.float32)).max())

    def upload_image(self, data_url: str, filename: str = "upload.png") -> Dict[str, Any]:
        if "," in data_url:
            raw = base64.b64decode(data_url.split(",", 1)[1])
        else:
            raw = base64.b64decode(data_url)
        ext = Path(filename).suffix.lstrip(".") or "png"
        out_path = self.assets.new_path("image", ext, prefix="ref")
        out_path.write_bytes(raw)
        asset = self.assets.register(
            kind="image",
            path=out_path,
            title=filename,
            meta={"uploaded": True},
        )
        return {"ok": True, "asset": asset}

    def upscale_image(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """2x or 4x Lanczos + UnsharpMask upscaler for any image asset."""
        from PIL import Image, ImageFilter

        t0 = time.perf_counter()
        asset_id = params.get("asset_id") or ""
        src = self.assets.resolve_path(asset_id)
        if not src:
            raise FileNotFoundError("Image asset not found")
        factor = max(1.5, min(4.0, float(params.get("factor", 2.0))))
        img = Image.open(src).convert("RGB")
        nw, nh = min(4096, int(img.width * factor)), min(4096, int(img.height * factor))
        up = img.resize((nw, nh), Image.Resampling.LANCZOS).filter(
            ImageFilter.UnsharpMask(radius=1.4, percent=135, threshold=3)
        )
        out_path = self.assets.new_path("image", "png", prefix="upscale")
        up.save(out_path, format="PNG")
        asset = self.assets.register(
            "image", out_path, title=f"Upscaled {nw}x{nh}",
            meta={"source_id": asset_id, "width": nw, "height": nh, "factor": factor,
                  "engine": "lanczos-unsharp", "elapsed_s": round(time.perf_counter() - t0, 2)},
        )
        return {"ok": True, "asset": asset}

    def generate_batch(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Generate 2..4 seed variations in one batch request."""
        count = max(2, min(4, int(params.get("count", 2))))
        base_seed = int(params.get("seed", int(time.time()) % 100000))
        out_assets: List[Dict[str, Any]] = []
        for i in range(count):
            p = dict(params)
            p["seed"] = base_seed + i * 17
            res = self.generate(p)
            out_assets.append(res["asset"])
        return {"ok": True, "assets": out_assets, "asset": out_assets[0], "count": len(out_assets)}

    def _generate_cloud_image(self, prompt: str, out_path: Path, width: int, height: int) -> None:
        import json
        import urllib.request

        base = (self.cfg.cloud_image_url or self.cfg.cloud_base_url).rstrip("/")
        url = f"{base}/images/generations"
        payload = {
            "model": self.cfg.cloud_image_model or "dall-e-3",
            "prompt": prompt,
            "size": f"{width}x{height}",
            "response_format": "b64_json",
        }
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"), method="POST",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.cfg.cloud_api_key}"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        item = (data.get("data") or [{}])[0]
        if item.get("b64_json"):
            out_path.write_bytes(base64.b64decode(item["b64_json"]))
        elif item.get("url"):
            with urllib.request.urlopen(item["url"], timeout=60) as ir:
                out_path.write_bytes(ir.read())
        else:
            raise RuntimeError("Cloud image API returned no image data")

    # --- Pure PIL / NumPy Procedural & Filter Helpers -------------------------

    def _apply_pil_edits(
        self,
        src_path: Path,
        out_path: Path,
        filters: Dict[str, Any],
        mask_b64: str,
        prompt: str,
    ) -> None:
        from PIL import Image, ImageEnhance, ImageFilter, ImageOps

        img = Image.open(src_path).convert("RGB")
        if filters.get("brightness", 1.0) != 1.0:
            img = ImageEnhance.Brightness(img).enhance(float(filters["brightness"]))
        if filters.get("contrast", 1.0) != 1.0:
            img = ImageEnhance.Contrast(img).enhance(float(filters["contrast"]))
        if filters.get("saturation", 1.0) != 1.0:
            img = ImageEnhance.Color(img).enhance(float(filters["saturation"]))
        if filters.get("sharpness", 1.0) != 1.0:
            img = ImageEnhance.Sharpness(img).enhance(float(filters["sharpness"]))
        if filters.get("blur", 0) and float(filters["blur"]) > 0:
            img = img.filter(ImageFilter.GaussianBlur(radius=float(filters["blur"])))
        if filters.get("flip_h"):
            img = ImageOps.mirror(img)
        if filters.get("flip_v"):
            img = ImageOps.flip(img)
        if filters.get("rotate"):
            img = img.rotate(-float(filters["rotate"]), expand=True)
        if filters.get("grayscale"):
            img = ImageOps.grayscale(img).convert("RGB")

        # If a mask was painted and we're in offline mode, blend a stylized procedural fill in the masked region
        if mask_b64 and "," in mask_b64:
            try:
                mask_raw = base64.b64decode(mask_b64.split(",", 1)[1])
                mask_img = Image.open(io.BytesIO(mask_raw)).convert("L").resize(img.size)
                tmp = out_path.with_suffix(".fill.png")
                self._render_procedural(
                    tmp,
                    prompt or "glowing accent",
                    img.width,
                    img.height,
                    seed=abs(hash(prompt)) % 99999,
                    mode="concept",
                    grade="none",
                )
                fill = Image.open(tmp).convert("RGB")
                img = Image.composite(fill, img, mask_img)
                tmp.unlink(missing_ok=True)
            except Exception:
                pass

        img.save(out_path, format="PNG")

    def _render_procedural(
        self,
        out_path: Path,
        prompt: str,
        width: int,
        height: int,
        seed: int,
        mode: str,
        grade: str,
    ) -> None:
        """Fast, rich, deterministic procedural concept artwork fallback (zero GPU needed)."""
        import numpy as np
        from PIL import Image, ImageDraw, ImageFilter

        h_bytes = hashlib.sha256(f"{prompt}|{seed}|{mode}".encode("utf-8")).digest()
        rng = np.random.default_rng(int.from_bytes(h_bytes[:8], "little"))

        # Pick harmonious palette seeded by prompt + mode
        palettes = {
            "cyberpunk": [(12, 16, 38), (94, 34, 168), (0, 224, 255), (255, 58, 152)],
            "sunset": [(22, 14, 42), (168, 48, 86), (255, 138, 66), (255, 224, 130)],
            "forest": [(10, 26, 24), (24, 78, 68), (74, 168, 120), (208, 242, 184)],
            "cinema": [(14, 22, 32), (28, 72, 92), (218, 132, 64), (244, 226, 198)],
            "noir": [(12, 12, 14), (54, 56, 62), (140, 144, 152), (235, 238, 244)],
        }
        pl = prompt.lower()
        if grade == "noir_bw" or "noir" in pl or mode == "sketch":
            pal = palettes["noir"]
        elif "cyber" in pl or "neon" in pl or grade == "cyberpunk_neon":
            pal = palettes["cyberpunk"]
        elif "forest" in pl or "nature" in pl or "tree" in pl:
            pal = palettes["forest"]
        elif "sunset" in pl or "gold" in pl or grade == "warm_golden":
            pal = palettes["sunset"]
        else:
            pal = list(palettes.values())[h_bytes[0] % len(palettes)]

        y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
        x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]

        # Layered atmospheric sky + wave horizon + bokeh glow
        c0 = np.array(pal[0], dtype=np.float32)
        c1 = np.array(pal[1], dtype=np.float32)
        c2 = np.array(pal[2], dtype=np.float32)
        c3 = np.array(pal[3], dtype=np.float32)

        t = np.clip(y * 1.15 + 0.08 * np.sin(x * 6.28 + float(rng.random() * 6)), 0, 1)
        canvas = (1 - t)[..., None] * c0 + t[..., None] * c1

        # Add radiant focal orb / sun / studio key light
        cx, cy = float(rng.uniform(0.25, 0.75)), float(rng.uniform(0.22, 0.52))
        dist = np.sqrt((x - cx) ** 2 + ((y - cy) * (height / width)) ** 2)
        glow = np.exp(-dist * 4.5)[..., None]
        core = np.exp(-((dist / 0.12) ** 2))[..., None]
        canvas = canvas + glow * c2 * 0.75 + core * c3 * 0.95

        # Layered parallax mountain/city silhouettes
        for layer_i in range(4):
            base_h = 0.56 + layer_i * 0.10
            freq = 3.0 + layer_i * 2.5
            phase = float(rng.uniform(0, 6.28))
            ridge = (
                base_h
                + 0.055 * np.sin(x * freq + phase)
                + 0.025 * np.cos(x * freq * 2.3 - phase)
            )
            mask = (y > ridge)[..., None]
            shade = c0 * (0.55 - layer_i * 0.10) + c1 * (0.18 - layer_i * 0.03)
            canvas = np.where(mask, shade, canvas)

        # Subtle film grain
        grain = rng.normal(0.0, 3.2, size=(height, width, 3)).astype(np.float32)
        arr = np.clip(canvas + grain, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr, mode="RGB")

        # Soft bokeh highlights
        overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        for _ in range(18):
            rx = int(rng.integers(0, width))
            ry = int(rng.integers(0, height))
            rr = int(rng.integers(8, max(16, width // 14)))
            col = pal[int(rng.integers(2, 4))]
            alpha = int(rng.integers(22, 68))
            draw.ellipse((rx - rr, ry - rr, rx + rr, ry + rr), fill=(*col, alpha))
        overlay = overlay.filter(ImageFilter.GaussianBlur(radius=6))
        img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
        img.save(out_path, format="PNG")
