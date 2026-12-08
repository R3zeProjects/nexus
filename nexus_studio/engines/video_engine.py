"""Video Studio Engine — Image-to-Video, Storyboard Timeline & Motion Sequence Synthesizer."""

from __future__ import annotations

import math
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

from ..config import StudioConfig
from .asset_store import AssetStore
from .image_engine import ImageStudioEngine


class VideoStudioEngine:
    """Generates smooth motion clips & multi-keyframe storyboards (WebP / GIF / MP4)."""

    MOTIONS = [
        "zoom_in",
        "zoom_out",
        "pan_left",
        "pan_right",
        "dolly_tilt",
        "orbit_pulse",
    ]

    def __init__(
        self, cfg: StudioConfig, assets: AssetStore, image_engine: ImageStudioEngine, registry=None
    ) -> None:
        self.cfg = cfg
        self.assets = assets
        self.image_engine = image_engine
        self.registry = registry
        self._video_pipe_cache: Dict[str, Any] = {}

    def generate(self, params: Dict[str, Any]) -> Dict[str, Any]:
        from PIL import Image, ImageDraw, ImageEnhance

        t0 = time.perf_counter()
        prompt = (params.get("prompt") or "Cinematic neon flythrough").strip()
        generation_mode = (params.get("generation_mode") or "native_video").lower()
        motion = params.get("motion") or "zoom_in"
        fps = max(6, min(24, int(params.get("fps", 12))))
        duration_s = max(1.0, min(10.0, float(params.get("duration_s", 3.0))))
        width = max(256, min(960, int(params.get("width", 512))))
        height = max(256, min(960, int(params.get("height", 384))))
        caption = (params.get("caption") or "").strip()
        fmt = (params.get("format") or "webp").lower()
        keyframe_ids: List[str] = list(params.get("keyframe_ids") or [])

        # Native Neural Video mode (DEFAULT): strictly requires a dedicated local/cloud video model!
        if generation_mode == "native_video":
            model = self.registry.require("video.native") if self.registry else None
            if model is None:
                raise RuntimeError("A native neural video model (Wan2.1 T2V 1.3B or LTX-Video 2B) is required.")
            return self._generate_native_video(model, params, prompt, width, height, fps, duration_s, caption, fmt, t0)

        # Collect or synthesize keyframe images
        keyframes: List[Image.Image] = []
        for aid in keyframe_ids:
            p = self.assets.resolve_path(aid)
            if p and p.exists():
                keyframes.append(Image.open(p).convert("RGB"))

        if not keyframes:
            # Storyboard: every non-empty prompt line = one AI keyframe rendered by nexus-image (default)
            use_ai = bool(params.get("use_ai_keyframe", True))
            shots = [s.strip() for s in prompt.splitlines() if s.strip()][:6] or [prompt]
            kw = max(256, int(round((width * 1.35) / 64.0)) * 64)
            kh = max(256, int(round((height * 1.35) / 64.0)) * 64)
            seed = int(params.get("seed", 1234))
            for i, shot in enumerate(shots):
                img_res = self.image_engine.generate(
                    {
                        "prompt": shot,
                        "width": kw,
                        "height": kh,
                        "mode": "cinema",
                        "seed": seed + i,
                        "spec": params.get("spec"),
                        "procedural_only": not use_ai,
                    }
                )
                p = self.assets.resolve_path(img_res["asset"]["id"])
                if p:
                    keyframes.append(Image.open(p).convert("RGB"))

        total_frames = max(8, int(round(fps * duration_s)))
        frames: List[Image.Image] = []

        # Overscan each keyframe so camera pans/zooms never show borders
        overscan_w = int(width * 1.35)
        overscan_h = int(height * 1.35)
        prepared = [
            kf.resize((overscan_w, overscan_h), Image.Resampling.LANCZOS)
            for kf in keyframes
        ]

        n_kf = len(prepared)
        from concurrent.futures import ThreadPoolExecutor

        def _render_frame(i: int):
            u = i / max(1, total_frames - 1)
            # Physics R&D v2: Hermite / Quadratic smooth state trajectory (zero jerk at endpoints)
            ease = u * u * (3.0 - 2.0 * u)
            if n_kf == 1:
                src = prepared[0]
            else:
                seg = u * (n_kf - 1)
                idx0 = min(n_kf - 1, int(seg))
                idx1 = min(n_kf - 1, idx0 + 1)
                blend = seg - idx0
                blend_s = blend * blend * (3.0 - 2.0 * blend)
                src = prepared[idx0] if idx0 == idx1 else Image.blend(prepared[idx0], prepared[idx1], blend_s)
            fr = self._camera_crop(src, width, height, motion, u, ease)
            if motion == "orbit_pulse":
                fr = ImageEnhance.Brightness(fr).enhance(1.0 + 0.06 * math.sin(2.0 * math.pi * u))
            if caption:
                fr = self._draw_caption(fr, caption)
            return fr

        with ThreadPoolExecutor(max_workers=min(4, max(1, total_frames // 4))) as pool:
            frames = list(pool.map(_render_frame, range(total_frames)))

        # Save output (Animated WebP, GIF, or MP4 if ffmpeg available)
        ext = "webp" if fmt not in ("gif", "mp4") else fmt
        if ext == "mp4" and shutil.which("ffmpeg") is None:
            ext = "webp"

        out_path = self.assets.new_path("video", ext, prefix=f"vid_{motion}")
        frame_ms = int(round(1000 / fps))

        if ext == "webp":
            frames[0].save(
                out_path,
                format="WEBP",
                save_all=True,
                append_images=frames[1:],
                duration=frame_ms,
                loop=0,
                quality=82,
            )
        elif ext == "gif":
            frames[0].save(
                out_path,
                format="GIF",
                save_all=True,
                append_images=frames[1:],
                duration=frame_ms,
                loop=0,
            )
        else:
            # Export via ffmpeg if installed
            tmp_dir = out_path.parent / f"_tmp_{out_path.stem}"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            for idx, fr in enumerate(frames):
                fr.save(tmp_dir / f"f_{idx:04d}.png")
            subprocess.run(
                [
                    "ffmpeg", "-y", "-framerate", str(fps),
                    "-i", str(tmp_dir / "f_%04d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    str(out_path),
                ],
                capture_output=True,
                check=False,
            )
            shutil.rmtree(tmp_dir, ignore_errors=True)

        asset = self.assets.register(
            kind="video",
            path=out_path,
            title=f"[Storyboard] {prompt[:34]}",
            prompt=prompt,
            parent_ids=keyframe_ids,
            meta={
                "generation_mode": "storyboard_preview",
                "width": width,
                "height": height,
                "fps": fps,
                "duration_s": duration_s,
                "frames": total_frames,
                "motion": motion,
                "format": ext,
                "keyframes": len(keyframes),
                "audio_asset_id": params.get("audio_asset_id") or "",
                "audio_url": (self.assets.get(params.get("audio_asset_id") or "") or {}).get("url", ""),
                "elapsed_s": round(time.perf_counter() - t0, 2),
            },
        )
        return {"ok": True, "asset": asset}

    def _generate_native_video(
        self, model, params: Dict[str, Any], prompt: str, width: int, height: int,
        fps: int, duration_s: float, caption: str, fmt: str, t0: float,
    ) -> Dict[str, Any]:
        """Run a real native neural text/image-to-video diffusers pipeline (Wan2.1 / LTX-Video / CogVideoX)."""
        import torch
        from diffusers import DiffusionPipeline
        from PIL import Image

        steps = max(8, min(50, int(params.get("num_inference_steps", 20))))
        guidance = float(params.get("guidance_scale", 5.0))
        neg_prompt = str(params.get("negative_prompt", "blurry, distorted, low quality, static"))
        seed = int(params.get("seed", int(time.time()) % 100000))
        num_frames = max(9, min(81, int(params.get("num_frames") or round(fps * duration_s))))
        # Round dims to multiple of 32 for DiT video models
        vw = max(256, (width // 32) * 32)
        vh = max(256, (height // 32) * 32)

        if model.path not in self._video_pipe_cache:
            pipe = DiffusionPipeline.from_pretrained(model.path, torch_dtype=torch.bfloat16)
            if torch.cuda.is_available():
                if hasattr(pipe, "enable_model_cpu_offload"):
                    pipe.enable_model_cpu_offload()
                else:
                    pipe.to("cuda")
            if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
                pipe.vae.enable_tiling()
            self._video_pipe_cache[model.path] = pipe
        pipe = self._video_pipe_cache[model.path]

        gen = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu").manual_seed(seed)
        out = pipe(
            prompt=prompt,
            negative_prompt=neg_prompt,
            width=vw,
            height=vh,
            num_frames=num_frames,
            num_inference_steps=steps,
            guidance_scale=guidance,
            generator=gen,
        )
        raw_frames = out.frames[0] if hasattr(out, "frames") else out[0]
        pil_frames = [
            (f if isinstance(f, Image.Image) else Image.fromarray(f)).convert("RGB")
            for f in raw_frames
        ]
        if caption:
            pil_frames = [self._draw_caption(fr, caption) for fr in pil_frames]

        ext = "webp" if fmt not in ("gif", "mp4") else fmt
        if ext == "mp4" and shutil.which("ffmpeg") is None:
            ext = "webp"
        out_path = self.assets.new_path("video", ext, prefix="native_vid")
        frame_ms = int(round(1000 / fps))
        pil_frames[0].save(
            out_path,
            format="WEBP" if ext == "webp" else "GIF",
            save_all=True,
            append_images=pil_frames[1:],
            duration=frame_ms,
            loop=0,
            **({"quality": 85} if ext == "webp" else {}),
        )

        asset = self.assets.register(
            "video", out_path, title=prompt[:44], prompt=prompt,
            meta={
                "generation_mode": "native_video",
                "model": model.name,
                "width": vw, "height": vh, "fps": fps,
                "frames": len(pil_frames), "steps": steps, "guidance_scale": guidance, "seed": seed,
                "format": ext,
                "audio_asset_id": params.get("audio_asset_id") or "",
                "audio_url": (self.assets.get(params.get("audio_asset_id") or "") or {}).get("url", ""),
                "elapsed_s": round(time.perf_counter() - t0, 2),
            },
        )
        return {"ok": True, "asset": asset}

    def _camera_crop(self, src, out_w: int, out_h: int, motion: str, u: float, ease: float):
        from PIL import Image

        sw, sh = src.size
        dx_max = sw - out_w
        dy_max = sh - out_h

        if motion == "zoom_in":
            scale = 1.0 - 0.24 * ease
            cw, ch = int(sw * scale), int(sh * scale)
            x0, y0 = (sw - cw) // 2, (sh - ch) // 2
            return src.crop((x0, y0, x0 + cw, y0 + ch)).resize(
                (out_w, out_h), Image.Resampling.LANCZOS
            )
        if motion == "zoom_out":
            scale = 0.76 + 0.24 * ease
            cw, ch = int(sw * scale), int(sh * scale)
            x0, y0 = (sw - cw) // 2, (sh - ch) // 2
            return src.crop((x0, y0, x0 + cw, y0 + ch)).resize(
                (out_w, out_h), Image.Resampling.LANCZOS
            )
        if motion == "pan_left":
            x0 = int(dx_max * (1.0 - ease))
            y0 = dy_max // 2
            return src.crop((x0, y0, x0 + out_w, y0 + out_h))
        if motion == "pan_right":
            x0 = int(dx_max * ease)
            y0 = dy_max // 2
            return src.crop((x0, y0, x0 + out_w, y0 + out_h))
        if motion == "dolly_tilt":
            x0 = int(dx_max * (0.2 + 0.6 * ease))
            y0 = int(dy_max * (0.8 - 0.6 * ease))
            return src.crop((x0, y0, x0 + out_w, y0 + out_h))
        # orbit_pulse
        x0 = int(dx_max * (0.5 + 0.42 * math.cos(2 * math.pi * u)))
        y0 = int(dy_max * (0.5 + 0.38 * math.sin(2 * math.pi * u)))
        return src.crop((x0, y0, x0 + out_w, y0 + out_h))

    def _draw_caption(self, frame, caption: str):
        from PIL import ImageDraw

        fr = frame.copy()
        draw = ImageDraw.Draw(fr, "RGBA")
        w, h = fr.size
        bar_h = 34
        draw.rectangle((0, h - bar_h, w, h), fill=(10, 12, 18, 175))
        draw.text((14, h - bar_h + 10), caption[:80], fill=(240, 244, 255, 255))
        return fr
