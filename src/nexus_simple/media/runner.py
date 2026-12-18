"""Orchestrator connecting NexusMemory LLM pixel/physics planning -> White/Silence Contour Dataset -> Tensor Executor."""
from __future__ import annotations

import json
from pathlib import Path
import queue
import re
import threading
import time
from typing import Any, Callable, Iterator

from ..runtimes.agent_modes import ToolRegistry, _extract_json_obj
from ..runtimes.local_llm import ThinkingEvent
from .image_gen import ImageGenerator
from .sound_gen import SoundGenerator
from .video_gen import VideoGenerator

_STREAM_DONE = object()

_IMAGE_SYS_PROMPT = (
    "You are an Image Concept & 3D Blueprint Planner. First form the cohesive subject anatomy and spatial layout on a white canvas (#ffffff), "
    "connecting anatomical parts in 3D via matching `group` + `smooth_k` + `z` depth, plus `transform: {rotate_deg, scale}` and `diffusion` refinement:\n"
    "- gradient: {op:'gradient', x, y, w, h, start_color, end_color, vertical:true}\n"
    "- rect / rounded_rect: {op:'rounded_rect', x, y, w, h, radius, fill, group?, z?, transform?}\n"
    "- circle: {op:'circle', cx, cy, r, fill, group?, z?, depth_radius?}\n"
    "- ellipse: {op:'ellipse', cx, cy, rx, ry, fill, group?, z?, smooth_k?}\n"
    "- polygon: {op:'polygon', points:[[x1,y1],[x2,y2],[x3,y3]], fill, group?, z?, transform?}\n"
    "- line / bezier: {op:'bezier', p0:[x,y], p1:[x,y], p2:[x,y], p3:[x,y], color, width, z?}\n"
    "Keep parts centered & proportioned (eyes/pupils/nose strictly inside head circle). Check [HOT MEMORY] / [MEMORY] for prior contour datasets when editing. "
    'Output ONLY compact JSON: {"width": 256, "height": 256, "background": "#ffffff", "lighting_3d": true, "diffusion": {"enabled": true, "style": "fur", "steps": 8, "strength": 0.28}, "layers": [...]}.'
)

_VIDEO_SYS_PROMPT = (
    "You are a precise Video & Physics Blueprint Planner. Starting from a white canvas (#ffffff), specify pixel-exact "
    "animated objects (`keyframes` with `t`, `easing`, or `velocity`, `gravity`, `bounce_bounds`, `spring`, `orbit`, `pulse`). "
    "Output ONLY compact valid JSON:\n"
    '{"width": 192, "height": 128, "fps": 12, "duration_s": 1.5, "background": "#ffffff", "objects": [{"id": "ball", "op": "circle", "cx": 30, "cy": 40, "r": 14, "fill": "#ef4444", "velocity": [90, 20], "gravity": [0, 180], "bounce_bounds": true}]}.'
)

_SOUND_SYS_PROMPT = (
    "You are a precise Acoustic & DSP Blueprint Planner. Starting from a silence canvas, specify sample-rate, duration, "
    "channels, audio events (`tone`: `sine`/`square`/`saw`/`triangle`, `fm`, `additive`, `pluck`, `chirp`, `noise`, "
    "`drum_kick`, `drum_snare`, `drum_hihat`), exact `start_s`, `duration_s`, `freq_hz` or `note` (e.g. 'C4'), `adsr`, `gain`, `pan`, "
    "and optional `effects` (`lowpass`, `highpass`, `bandpass`, `echo`, `saturate`). Output ONLY compact valid JSON:\n"
    '{"sample_rate": 22050, "duration_s": 1.5, "channels": 1, "events": [{"id": "lead", "op": "fm", "note": "A4", "start_s": 0.0, "duration_s": 0.6, "gain": 0.7, "adsr": [0.02, 0.1, 0.6, 0.15]}], "effects": [{"op": "echo", "delay_ms": 140, "feedback": 0.3, "mix": 0.25}]}.'
)


_STRAY_NUM_QUOTE_RE = re.compile(r':\s*(-?\d+(?:\.\d+)?)"(\s*[,}\]])')


def _sanitize_json_text(text: str) -> str:
    """Fix minor LLM numeric typos such as `: 32",` without mutating valid strings."""
    return _STRAY_NUM_QUOTE_RE.sub(r": \1\2", text or "")


def _recover_truncated_blueprint(text: str, list_key: str) -> dict[str, Any] | None:
    """Salvage valid top-level fields and complete item dicts if JSON output truncated near the end."""
    raw = _sanitize_json_text(text).strip()
    if not raw or f'"{list_key}"' not in raw:
        return None
    idx = raw.find(f'"{list_key}"')
    arr_start = raw.find("[", idx)
    if arr_start == -1:
        return None
    decoder = json.JSONDecoder()
    items: list[dict[str, Any]] = []
    pos = arr_start + 1
    n = len(raw)
    while pos < n:
        while pos < n and raw[pos] in " \t\r\n,":
            pos += 1
        if pos >= n or raw[pos] == "]":
            break
        try:
            item, end = decoder.raw_decode(raw, pos)
            if isinstance(item, dict):
                items.append(item)
            pos = end
        except ValueError:
            break
    if not items:
        return None
    out: dict[str, Any] = {list_key: items}
    for num_key in ("width", "height", "fps", "sample_rate", "channels"):
        m = re.search(rf'"{num_key}"\s*:\s*(\d+)', raw[:idx])
        if m:
            out[num_key] = int(m.group(1))
    m_dur = re.search(r'"duration_s"\s*:\s*([0-9]+(?:\.[0-9]+)?)', raw[:idx])
    if m_dur:
        out["duration_s"] = float(m_dur.group(1))
    m_bg = re.search(r'"background"\s*:\s*"([^"]+)"', raw[:idx])
    if m_bg:
        out["background"] = m_bg.group(1)
    return out


def _emit(
    on_event: Callable[[ThinkingEvent], None] | None,
    stage: str,
    kind: str,
    text: str,
    t0: float,
    mode: str = "fast",
    meta: dict[str, Any] | None = None,
) -> None:
    if on_event is None:
        return
    on_event(
        ThinkingEvent(
            stage=stage,
            kind=kind,
            text=text,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            reasoning_mode=mode,
            meta=meta or {},
        )
    )


def _default_output_dir(memory, subdir: str) -> Path:
    cfg = getattr(getattr(memory, "ctrl", None), "config", None)
    db_p = getattr(cfg, "fact_db_path", ":memory:") if cfg else ":memory:"
    if db_p and db_p != ":memory:":
        base = Path(db_p).resolve().parent / "media_outputs" / subdir
    else:
        base = Path.cwd() / "media_outputs" / subdir
    base.mkdir(parents=True, exist_ok=True)
    return base


class MediaRunner:
    """Runs `image-generator`, `video-generator`, and `sound-generator` with contour memory persistence."""

    def __init__(self, memory) -> None:
        self.memory = memory
        self.image_gen = ImageGenerator()
        self.video_gen = VideoGenerator()
        self.sound_gen = SoundGenerator()

    def _plan_spec_with_llm(
        self,
        *,
        kind: str,
        prompt: str,
        sys_prompt: str,
        defaults: dict[str, Any],
        reasoning_mode: str,
        on_event: Callable[[ThinkingEvent], None] | None,
        on_think: Callable[[str], None] | None,
        stream: bool | None,
        t0: float,
    ) -> tuple[dict[str, Any], dict[str, int]]:
        _emit(on_event, "media_plan", "status", f"Planning pixel/physics {kind} blueprint...", t0, reasoning_mode)
        list_key = {"image": "layers", "video": "objects", "sound": "events"}.get(kind, "layers")
        target_max_tok = max(2400 if reasoning_mode != "fast" else 1600, getattr(self.memory.llm.cfg, "max_tokens", 512))
        res = self.memory.ask(
            f"Design the complete pixel/physics JSON blueprint for ({kind}):\n{prompt}",
            system_prompt=sys_prompt,
            reasoning_mode=reasoning_mode,
            json_mode=False,
            max_tokens=target_max_tok,
            stream=stream,
            use_cache=False,
            on_think=on_think,
            on_event=(lambda ev: on_event(ev) if (on_event and ev.stage != "done") else None),
        )
        raw_ans = _sanitize_json_text(res.get("answer") or "")
        obj = _extract_json_obj(raw_ans) or _recover_truncated_blueprint(raw_ans, list_key)
        if not isinstance(obj, dict):
            raise ValueError(f"LLM did not return a valid JSON blueprint for {kind}: {raw_ans[:200]}")
        merged = {**defaults, **obj}
        tokens = {
            "prompt_tokens": int(res.get("prompt_tokens") or 0),
            "completion_tokens": int(res.get("completion_tokens") or 0),
            "reasoning_tokens": int(res.get("reasoning_tokens") or 0),
        }
        return merged, tokens

    def _persist_contour_memory(self, kind: str, stem: str, result: dict[str, Any]) -> None:
        """Persist compact contour dataset to Hot Memory, WorkingMemory, and full JSON to Cold Archive."""
        ctx_rec = result.get("context_record") or ""
        if ctx_rec:
            self.memory.pipeline.record_turn("assistant", ctx_rec, turn_id=self.memory.ctrl.turn_count)
            self.memory.promote_hot(ctx_rec, source=f"{kind}_contour:{stem}", priority=2.6)
        tiered = getattr(self.memory, "tiered", None)
        if tiered is not None and result.get("contour_dataset") is not None:
            full_json = json.dumps(result["contour_dataset"], ensure_ascii=False)
            tiered.record_cold(
                f"{ctx_rec}\n{full_json}",
                source=f"{kind}_contour_dataset:{stem}",
                doc_id=f"{kind}_{stem}",
                rev=self.memory.ctrl.turn_count,
            )
        if hasattr(self.memory, "_bump_mutation"):
            self.memory._bump_mutation()

    def generate_image(
        self,
        prompt: str = "",
        *,
        spec: dict[str, Any] | None = None,
        width: int = 256,
        height: int = 256,
        background: str = "#ffffff",
        output_dir: str | Path | None = None,
        stem: str | None = None,
        save_sobel_contours: bool = False,
        diffuse: bool | None = None,
        diffusion_style: str = "painterly",
        diffusion_steps: int = 8,
        diffusion_strength: float = 0.28,
        lighting_3d: bool | None = None,
        reasoning_mode: str = "fast",
        on_event: Callable[[ThinkingEvent], None] | None = None,
        on_think: Callable[[str], None] | None = None,
        stream: bool | None = None,
    ) -> dict[str, Any]:
        """Image-generator mode: white canvas -> contour/3D dataset -> matrix + 3D shading -> tensor diffusion."""
        t0 = time.perf_counter()
        llm_tokens = {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0}
        if spec is None:
            if not (prompt or "").strip():
                raise ValueError("Provide either `prompt` or explicit `spec` dict for generate_image")
            resolved_spec, llm_tokens = self._plan_spec_with_llm(
                kind="image",
                prompt=prompt,
                sys_prompt=_IMAGE_SYS_PROMPT,
                defaults={"width": width, "height": height, "background": background},
                reasoning_mode=reasoning_mode,
                on_event=on_event,
                on_think=on_think,
                stream=stream,
                t0=t0,
            )
            eff_diffuse = True if diffuse is None else bool(diffuse)
        else:
            resolved_spec = {"width": width, "height": height, "background": background, **spec}
            eff_diffuse = bool(diffuse) if diffuse is not None else bool((resolved_spec.get("diffusion") or {}).get("enabled", False))
        if save_sobel_contours:
            resolved_spec["save_sobel_contours"] = True
        if lighting_3d is not None:
            resolved_spec["lighting_3d"] = bool(lighting_3d)
        if eff_diffuse:
            dcfg = dict(resolved_spec.get("diffusion") or {})
            dcfg.setdefault("style", diffusion_style)
            dcfg.setdefault("steps", diffusion_steps)
            dcfg.setdefault("strength", diffusion_strength)
            dcfg["enabled"] = True
            resolved_spec["diffusion"] = dcfg
        elif diffuse is False and isinstance(resolved_spec.get("diffusion"), dict):
            resolved_spec["diffusion"] = {**resolved_spec["diffusion"], "enabled": False}

        out_path = Path(output_dir) if output_dir is not None else _default_output_dir(self.memory, "images")
        safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem or f"img_{int(time.time() * 1000)}")

        _emit(on_event, "contour", "status", f"Stage 1: white canvas {resolved_spec['width']}x{resolved_spec['height']} + contour/3D dataset", t0, reasoning_mode)
        _emit(on_event, "render", "status", f"Stage 2-3: matrix rasterizer + 3D shading + diffusion (enabled={eff_diffuse})", t0, reasoning_mode)
        res = self.image_gen.render(resolved_spec, output_dir=out_path, stem=safe_stem)
        self._persist_contour_memory("image", safe_stem, res)
        _emit(on_event, "memory", "status", f"Contour dataset memorized ({res['contour_dataset']['element_count']} elements)", t0, reasoning_mode)

        full = {**res, **llm_tokens, "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2)}
        _emit(on_event, "done", "metrics", f"image_ready {res['width']}x{res['height']} ops={res['ops_executed']} -> {Path(res['image_path']).name}", t0, reasoning_mode, {"result": full})
        return full

    def generate_video(
        self,
        prompt: str = "",
        *,
        spec: dict[str, Any] | None = None,
        width: int = 192,
        height: int = 128,
        fps: int = 12,
        duration_s: float = 1.5,
        background: str = "#ffffff",
        video_format: str = "apng",
        diffuse: bool | None = None,
        diffusion_style: str = "painterly",
        diffusion_steps: int = 5,
        diffusion_strength: float = 0.22,
        lighting_3d: bool | None = None,
        output_dir: str | Path | None = None,
        stem: str | None = None,
        reasoning_mode: str = "fast",
        on_event: Callable[[ThinkingEvent], None] | None = None,
        on_think: Callable[[str], None] | None = None,
        stream: bool | None = None,
    ) -> dict[str, Any]:
        """Video-generator mode: white canvas -> contour keyframes -> 3D physics + temporal diffusion -> APNG/AVI."""
        t0 = time.perf_counter()
        llm_tokens = {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0}
        if spec is None:
            if not (prompt or "").strip():
                raise ValueError("Provide either `prompt` or explicit `spec` dict for generate_video")
            resolved_spec, llm_tokens = self._plan_spec_with_llm(
                kind="video",
                prompt=prompt,
                sys_prompt=_VIDEO_SYS_PROMPT,
                defaults={"width": width, "height": height, "fps": fps, "duration_s": duration_s, "background": background},
                reasoning_mode=reasoning_mode,
                on_event=on_event,
                on_think=on_think,
                stream=stream,
                t0=t0,
            )
            eff_diffuse = True if diffuse is None else bool(diffuse)
        else:
            resolved_spec = {"width": width, "height": height, "fps": fps, "duration_s": duration_s, "background": background, **spec}
            eff_diffuse = bool(diffuse) if diffuse is not None else bool((resolved_spec.get("diffusion") or {}).get("enabled", False))
        if lighting_3d is not None:
            resolved_spec["lighting_3d"] = bool(lighting_3d)
        if eff_diffuse:
            dcfg = dict(resolved_spec.get("diffusion") or {})
            dcfg.setdefault("style", diffusion_style)
            dcfg.setdefault("steps", diffusion_steps)
            dcfg.setdefault("strength", diffusion_strength)
            dcfg["enabled"] = True
            resolved_spec["diffusion"] = dcfg

        out_path = Path(output_dir) if output_dir is not None else _default_output_dir(self.memory, "videos")
        safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem or f"vid_{int(time.time() * 1000)}")

        _emit(on_event, "contour", "status", f"Stage 1: white canvas + motion contour keyframes ({resolved_spec['fps']}fps x {resolved_spec['duration_s']}s)", t0, reasoning_mode)
        _emit(on_event, "render", "status", f"Stage 2: rendering video tensor frames ({video_format})", t0, reasoning_mode)
        res = self.video_gen.render(resolved_spec, output_dir=out_path, stem=safe_stem, video_format=video_format)
        self._persist_contour_memory("video", safe_stem, res)
        _emit(on_event, "memory", "status", f"Video contour keyframes memorized ({len(res['contour_dataset']['keyframes'])} keyframes)", t0, reasoning_mode)

        full = {**res, **llm_tokens, "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2)}
        _emit(on_event, "done", "metrics", f"video_ready frames={res['frame_count']} -> {Path(res['video_path']).name}", t0, reasoning_mode, {"result": full})
        return full

    def generate_sound(
        self,
        prompt: str = "",
        *,
        spec: dict[str, Any] | None = None,
        sample_rate: int = 22050,
        duration_s: float = 1.5,
        channels: int = 1,
        output_dir: str | Path | None = None,
        stem: str | None = None,
        reasoning_mode: str = "fast",
        on_event: Callable[[ThinkingEvent], None] | None = None,
        on_think: Callable[[str], None] | None = None,
        stream: bool | None = None,
    ) -> dict[str, Any]:
        """Sound-generator mode: silence canvas -> acoustic ADSR/pitch contour dataset (memorized) -> DSP WAV."""
        t0 = time.perf_counter()
        llm_tokens = {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0}
        if spec is None:
            if not (prompt or "").strip():
                raise ValueError("Provide either `prompt` or explicit `spec` dict for generate_sound")
            resolved_spec, llm_tokens = self._plan_spec_with_llm(
                kind="sound",
                prompt=prompt,
                sys_prompt=_SOUND_SYS_PROMPT,
                defaults={"sample_rate": sample_rate, "duration_s": duration_s, "channels": channels},
                reasoning_mode=reasoning_mode,
                on_event=on_event,
                on_think=on_think,
                stream=stream,
                t0=t0,
            )
        else:
            resolved_spec = {"sample_rate": sample_rate, "duration_s": duration_s, "channels": channels, **spec}

        out_path = Path(output_dir) if output_dir is not None else _default_output_dir(self.memory, "audio")
        safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem or f"snd_{int(time.time() * 1000)}")

        _emit(on_event, "contour", "status", f"Stage 1: silence canvas + acoustic envelope contour sheet ({resolved_spec['sample_rate']}Hz)", t0, reasoning_mode)
        _emit(on_event, "render", "status", "Stage 2: synthesizing DSP audio waveforms & effects -> WAV", t0, reasoning_mode)
        res = self.sound_gen.render(resolved_spec, output_dir=out_path, stem=safe_stem)
        self._persist_contour_memory("sound", safe_stem, res)
        _emit(on_event, "memory", "status", f"Audio contour dataset memorized ({res['contour_dataset']['event_count']} events)", t0, reasoning_mode)

        full = {**res, **llm_tokens, "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2)}
        _emit(on_event, "done", "metrics", f"sound_ready samples={res['sample_count']} -> {Path(res['audio_path']).name}", t0, reasoning_mode, {"result": full})
        return full

    generate_audio = generate_sound

    def _stream(self, fn: Callable[..., dict[str, Any]], *args: Any, **kwargs: Any) -> Iterator[ThinkingEvent]:
        events: queue.Queue[Any] = queue.Queue()
        errors: list[BaseException] = []

        def on_ev(ev: ThinkingEvent) -> None:
            events.put(ev)

        def worker() -> None:
            try:
                fn(*args, **kwargs, stream=True, on_event=on_ev)
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)
            finally:
                events.put(_STREAM_DONE)

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        while True:
            item = events.get()
            if item is _STREAM_DONE:
                break
            yield item
        t.join()
        if errors:
            raise errors[0]

    def stream_image(self, prompt: str = "", **kwargs: Any) -> Iterator[ThinkingEvent]:
        return self._stream(self.generate_image, prompt, **kwargs)

    def stream_video(self, prompt: str = "", **kwargs: Any) -> Iterator[ThinkingEvent]:
        return self._stream(self.generate_video, prompt, **kwargs)

    def stream_sound(self, prompt: str = "", **kwargs: Any) -> Iterator[ThinkingEvent]:
        return self._stream(self.generate_sound, prompt, **kwargs)

    stream_audio = stream_sound


def media_tools(memory, *, output_dir: str | Path | None = None) -> ToolRegistry:
    """Build a ToolRegistry exposing image-generator, video-generator, and sound-generator tools."""
    reg = ToolRegistry()
    reg.register(
        "image_generator",
        "Render an image from explicit JSON spec or prompt (white canvas -> contours -> PNG).",
        lambda spec_json="", prompt="": memory.generate_image(
            prompt=prompt,
            spec=json.loads(spec_json) if spec_json else None,
            output_dir=output_dir,
        ),
        parameters={
            "type": "object",
            "properties": {"prompt": {"type": "string"}, "spec_json": {"type": "string"}},
        },
    )
    reg.register(
        "video_generator",
        "Render a procedural physics/keyframe video from JSON spec or prompt (APNG/AVI).",
        lambda spec_json="", prompt="": memory.generate_video(
            prompt=prompt,
            spec=json.loads(spec_json) if spec_json else None,
            output_dir=output_dir,
        ),
        parameters={
            "type": "object",
            "properties": {"prompt": {"type": "string"}, "spec_json": {"type": "string"}},
        },
    )
    reg.register(
        "sound_generator",
        "Synthesize DSP procedural audio/SFX/music from JSON spec or prompt (WAV + contour dataset).",
        lambda spec_json="", prompt="": memory.generate_sound(
            prompt=prompt,
            spec=json.loads(spec_json) if spec_json else None,
            output_dir=output_dir,
        ),
        parameters={
            "type": "object",
            "properties": {"prompt": {"type": "string"}, "spec_json": {"type": "string"}},
        },
    )
    return reg
