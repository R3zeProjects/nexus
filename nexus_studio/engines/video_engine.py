"""Video Studio Engine — Image-to-Video, Storyboard Timeline & Motion Sequence Synthesizer."""

from __future__ import annotations

import math
import shutil
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, List

from ..config import StudioConfig
from ..neural_bridge import accelerate_studio_model
from .asset_store import AssetStore
from .image_engine import ImageStudioEngine


def temporal_cosine_dissolve(frames_a: List[Any], frames_b: List[Any], overlap_frames: int = 4) -> List[Any]:
    """Seamlessly transition two PIL frame sequences using C^1 raised-cosine optical dissolve."""
    from PIL import Image

    if not frames_a:
        return list(frames_b)
    if not frames_b:
        return list(frames_a)
    ov = max(0, min(int(overlap_frames), len(frames_a) // 2, len(frames_b) // 2))
    if ov < 1:
        return list(frames_a) + list(frames_b)
    out = list(frames_a[:-ov])
    for i in range(ov):
        u = (i + 1) / float(ov + 1)
        alpha = 0.5 * (1.0 - math.cos(math.pi * u))
        out.append(Image.blend(frames_a[len(frames_a) - ov + i], frames_b[i], alpha))
    out.extend(frames_b[ov:])
    return out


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
        from PIL import Image, ImageEnhance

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
            # v0.4.0: C^2 Quintic smootherstep trajectory (zero velocity AND zero acceleration jerk at endpoints)
            ease = u * u * u * (u * (u * 6.0 - 15.0) + 10.0)
            if n_kf == 1:
                src = prepared[0]
            else:
                seg = u * (n_kf - 1)
                idx0 = min(n_kf - 1, int(seg))
                idx1 = min(n_kf - 1, idx0 + 1)
                blend = seg - idx0
                blend_s = 0.5 * (1.0 - math.cos(math.pi * blend))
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
            self._export_mp4(frames, fps, out_path, params.get("audio_asset_id") or "")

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
                "duration_s": total_frames / fps if ext == "mp4" else duration_s,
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

        spec = params.get("spec") or getattr(self.cfg, "image_spec", "ultra:hq")
        cache_key = f"{model.path}|{spec}"
        if cache_key not in self._video_pipe_cache:
            pipe = DiffusionPipeline.from_pretrained(model.path, torch_dtype=torch.bfloat16)
            pipe, accel_info = accelerate_studio_model(
                pipe, self.cfg, spec=spec, modality="video", model_id=model.name
            )
            if torch.cuda.is_available() and not accel_info.get("streaming") and hasattr(pipe, "enable_model_cpu_offload"):
                if getattr(self.cfg, "max_vram_gb", None) and float(self.cfg.max_vram_gb) <= 8.0:
                    pipe.enable_model_cpu_offload()
            self._video_pipe_cache[cache_key] = (pipe, accel_info)
        pipe, accel_info = self._video_pipe_cache[cache_key]

        shots = [s.strip() for s in prompt.splitlines() if s.strip()][:4] or [prompt]
        transition_frames = max(0, min(12, int(params.get("transition_frames", 4))))
        pil_frames: List[Image.Image] = []
        per_shot_frames = max(9, num_frames // len(shots) + (transition_frames if len(shots) > 1 else 0))

        for s_idx, shot_prompt in enumerate(shots):
            gen = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu").manual_seed(seed + s_idx)
            out = pipe(
                prompt=shot_prompt,
                negative_prompt=neg_prompt,
                width=vw,
                height=vh,
                num_frames=per_shot_frames,
                num_inference_steps=steps,
                guidance_scale=guidance,
                generator=gen,
            )
            raw_frames = out.frames[0] if hasattr(out, "frames") else out[0]
            shot_pil = [
                (f if isinstance(f, Image.Image) else Image.fromarray(f)).convert("RGB")
                for f in raw_frames
            ]
            pil_frames = temporal_cosine_dissolve(pil_frames, shot_pil, transition_frames) if pil_frames else shot_pil

        if caption:
            pil_frames = [self._draw_caption(fr, caption) for fr in pil_frames]

        ext = "webp" if fmt not in ("gif", "mp4") else fmt
        out_path = self.assets.new_path("video", ext, prefix="native_vid")
        frame_ms = int(round(1000 / fps))
        if ext in ("webp", "gif"):
            pil_frames[0].save(
                out_path,
                format="WEBP" if ext == "webp" else "GIF",
                save_all=True,
                append_images=pil_frames[1:],
                duration=frame_ms,
                loop=0,
                **({"quality": 85} if ext == "webp" else {}),
            )
        else:
            self._export_mp4(pil_frames, fps, out_path, params.get("audio_asset_id") or "")

        asset = self.assets.register(
            "video", out_path, title=prompt[:44], prompt=prompt,
            meta={
                "generation_mode": "native_video",
                "duration_s": len(pil_frames) / fps,
                "model": model.name,
                "accelerator": accel_info,
                "shots": len(shots),
                "transition_frames": transition_frames,
                "width": vw, "height": vh, "fps": fps,
                "frames": len(pil_frames), "steps": steps, "guidance_scale": guidance, "seed": seed,
                "format": ext,
                "audio_asset_id": params.get("audio_asset_id") or "",
                "audio_url": (self.assets.get(params.get("audio_asset_id") or "") or {}).get("url", ""),
                "elapsed_s": round(time.perf_counter() - t0, 2),
            },
        )
        return {"ok": True, "asset": asset}

    def _export_mp4(self, frames: list[Any], fps: int, output: Path, audio_id: str) -> None:
        """Publish only a complete FFmpeg encode, never a partial file or fallback format."""
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError(
                "MP4 export needs ffmpeg with libx264. Choose WebP or GIF for silent previews."
            )
        if not frames:
            raise ValueError("MP4 export needs at least one frame")
        audio = self.assets.resolve_path(audio_id) if audio_id else None
        if audio_id and (audio is None or not audio.is_file()):
            raise ValueError("Selected audio asset is unavailable")

        with TemporaryDirectory(dir=output.parent, prefix="_encode_") as folder:
            staging = Path(folder)
            clip = staging / "clip.mp4"
            for i, frame in enumerate(frames):
                frame.save(staging / f"f_{i:04d}.png")
            cmd = [
                ffmpeg,
                "-nostdin",
                "-v",
                "error",
                "-xerror",
                "-progress",
                "pipe:1",
                "-nostats",
                "-framerate",
                str(fps),
                "-i",
                str(staging / "f_%04d.png"),
            ]
            if audio is not None:
                # The frame stream owns the timeline. Never let a short audio clip cut it.
                seconds = len(frames) / fps
                fade = max(0.0, seconds - 0.35)
                cmd += [
                    "-i",
                    str(audio),
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-af",
                    f"asetpts=PTS-STARTPTS,apad,atrim=duration={seconds:.9f},afade=t=out:st={fade:.9f}:d=0.35",
                    "-c:a",
                    "aac",
                ]
            cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip)]
            try:
                result = subprocess.run(cmd, capture_output=True, timeout=180, check=False)
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise RuntimeError("MP4 export: ffmpeg could not finish") from exc
            if result.returncode:
                raise RuntimeError(
                    f"MP4 export: ffmpeg failed (exit {result.returncode}); check codecs and inputs"
                )
            progress = dict(line.split(b"=", 1) for line in result.stdout.splitlines() if b"=" in line)
            if (
                progress.get(b"progress") != b"end"
                or progress.get(b"frame", b"").strip() != str(len(frames)).encode()
                or not clip.is_file()
                or clip.stat().st_size < 32
            ):
                raise RuntimeError("MP4 export: incomplete ffmpeg output")
            with clip.open("rb") as stream:
                if stream.read(8)[4:] != b"ftyp":
                    raise RuntimeError("MP4 export: invalid container")
            clip.replace(output)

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
