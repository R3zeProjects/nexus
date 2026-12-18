"""Zero-dependency Threaded HTTP + SSE Server for Nexus Code (nexus-studio)."""

from __future__ import annotations

import json
import mimetypes
import traceback
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict
from urllib.parse import parse_qs, urlparse

from . import __app_name__, __version__
from .config import PROVIDER_PRESETS, StudioConfig, get_system_telemetry
from .models import ModelRegistry, ModelRequiredError
from .neural_bridge import get_bridge_telemetry
from .platform_core import AdmissionError, JobManager, PolicySnapshot, QualityReport, ResourceGovernor
from .engines import (
    AssetStore,
    AudioStudioEngine,
    ChatEngine,
    CodeEngine,
    ImageStudioEngine,
    Model3DStudioEngine,
    VideoStudioEngine,
    VoiceStudioEngine,
)
from .engines.voice_engine import VOICE_PRESETS

WEB_DIR = Path(__file__).resolve().parent / "web"

mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("text/css", ".css")
mimetypes.add_type("image/webp", ".webp")
mimetypes.add_type("model/gltf-binary", ".glb")
mimetypes.add_type("audio/wav", ".wav")


class StudioContext:
    """Holds shared config, local model registry, and all 7 studio engines."""

    def __init__(self, cfg: StudioConfig) -> None:
        self.cfg = cfg
        self.registry = ModelRegistry(cfg)
        self.governor = ResourceGovernor()
        self.jobs = JobManager()
        self.assets = AssetStore(cfg.assets_dir)
        self.chat = ChatEngine(cfg, self.registry)
        self.code = CodeEngine(cfg)
        self.image = ImageStudioEngine(cfg, self.assets, self.registry)
        self.video = VideoStudioEngine(cfg, self.assets, self.image, self.registry)
        self.audio = AudioStudioEngine(cfg, self.assets, self.registry)
        self.voice = VoiceStudioEngine(cfg, self.assets, self.registry)
        self.model3d = Model3DStudioEngine(cfg, self.assets, self.registry)


def create_server(cfg: StudioConfig) -> ThreadingHTTPServer:
    ctx = StudioContext(cfg)

    class StudioHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            # Quiet concise logging
            pass

        def _send_json(self, data: Any, status: int = 200) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_file(self, path: Path) -> None:
            if not path.is_file():
                self._send_json({"error": "Not found"}, 404)
                return
            mime, _ = mimetypes.guess_type(str(path))
            raw = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mime or "application/octet-stream")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            body = self.rfile.read(length)
            return json.loads(body.decode("utf-8"))

        # --- GET --------------------------------------------------------------

        def do_GET(self) -> None:
            try:
                parsed = urlparse(self.path)
                path = parsed.path
                qs = {k: v[0] for k, v in parse_qs(parsed.query).items()}

                if path == "/api/health":
                    return self._send_json(
                        {"ok": True, "app": __app_name__, "version": __version__}
                    )
                if path == "/api/system":
                    return self._send_json(
                        {
                            "app": __app_name__,
                            "version": __version__,
                            "config": asdict(ctx.cfg),
                            "telemetry": get_system_telemetry(ctx.cfg),
                            "providers": PROVIDER_PRESETS,
                            "image_modes": ctx.image.MODES,
                            "image_specs": ctx.image.SPECS,
                            "image_grades": ctx.image.GRADES,
                            "video_motions": ctx.video.MOTIONS,
                            "audio_moods": ctx.audio.MOODS,
                            "audio_sfx": ctx.audio.SFX_TYPES,
                            "voice_presets": {k: v["label"] for k, v in VOICE_PRESETS.items()},
                            "model3d_presets": ctx.model3d.PRESETS,
                            "model3d_textures": ctx.model3d.TEXTURE_STYLES,
                            "neural_accelerator": get_bridge_telemetry(),
                            "models_summary": ctx.registry.summary(force=False),
                        }
                    )
                if path == "/api/models":
                    return self._send_json(ctx.registry.summary(force=qs.get("force") == "1"))
                if path == "/api/voice/voices":
                    return self._send_json(ctx.voice.list_voices())
                if path == "/api/voice/presets":
                    return self._send_json({"presets": VOICE_PRESETS})
                if path == "/api/chat/threads":
                    return self._send_json({"threads": ctx.chat.list_threads()})
                if path == "/api/chat/thread":
                    return self._send_json(ctx.chat.get_thread(qs.get("id", "")))
                if path == "/api/chat/models":
                    return self._send_json(ctx.chat.list_models())
                if path == "/api/chat/memory":
                    return self._send_json(ctx.chat.memory_stats())
                if path == "/api/code/tree":
                    return self._send_json(ctx.code.list_tree(qs.get("path", "")))
                if path == "/api/code/file":
                    return self._send_json(ctx.code.read_file(qs.get("path", "")))
                if path == "/api/code/search":
                    return self._send_json(
                        ctx.code.search(qs.get("q", ""), qs.get("regex") == "1")
                    )
                if path == "/api/code/symbols":
                    return self._send_json(ctx.code.list_symbols(qs.get("path", "")))
                if path == "/api/code/git/status":
                    return self._send_json(ctx.code.git_status())
                if path == "/api/code/git/diff":
                    return self._send_json(ctx.code.git_diff(qs.get("path", "")))
                if path == "/api/code/plan":
                    return self._send_json(ctx.code.get_plan())
                if path == "/api/image/cache":
                    return self._send_json(ctx.image.cache_stats())
                if path == "/api/assets":
                    return self._send_json(
                        {"assets": ctx.assets.list(kind=qs.get("kind"))}
                    )
                if path == "/api/assets/verify":
                    return self._send_json(ctx.assets.verify_integrity(qs.get("id", "")))
                if path == "/api/assets/lineage":
                    return self._send_json({"lineage": ctx.assets.lineage(qs.get("id", ""))})
                if path == "/api/assets/export_bundle":
                    zp = ctx.assets.export_bundle_zip()
                    return self._send_file(zp)
                if path == "/api/v1/jobs":
                    return self._send_json({"jobs": ctx.jobs.list(), "policy": asdict(PolicySnapshot.compile(ctx.cfg))})
                if path.startswith("/api/v1/jobs/"):
                    jid = path.split("/")[-1]
                    job = ctx.jobs.get(jid)
                    return self._send_json(job or {"error": "Job not found"}, 200 if job else 404)

                # Serve generated assets
                if path.startswith("/assets/"):
                    rel = path[len("/assets/"):]
                    full = ctx.assets.resolve_path(rel)
                    if full:
                        return self._send_file(full)
                    return self._send_json({"error": "Asset not found"}, 404)

                # Serve static frontend UI
                rel_web = "index.html" if path in ("/", "") else path.lstrip("/")
                target = (WEB_DIR / rel_web).resolve()
                try:
                    target.relative_to(WEB_DIR.resolve())
                except ValueError:
                    return self._send_json({"error": "Forbidden"}, 403)
                if target.is_file():
                    return self._send_file(target)
                return self._send_file(WEB_DIR / "index.html")
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, 500)

        # --- POST -------------------------------------------------------------

        def do_POST(self) -> None:
            try:
                parsed = urlparse(self.path)
                path = parsed.path
                body = self._read_json()

                # SSE Streaming Chat
                if path == "/api/chat/stream":
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    for ev in ctx.chat.stream_chat(
                        thread_id=body.get("thread_id", ""),
                        user_message=body.get("message", ""),
                        system_prompt=body.get("system_prompt"),
                        code_context=body.get("code_context"),
                        temperature=body.get("temperature"),
                        max_tokens=body.get("max_tokens"),
                    ):
                        chunk = f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8")
                        self.wfile.write(chunk)
                        self.wfile.flush()
                    return

                if path == "/api/config":
                    return self._send_json({"ok": True, "config": ctx.cfg.update(body)})

                if path == "/api/chat/threads":
                    return self._send_json(ctx.chat.create_thread(body.get("title", "New Chat")))
                if path == "/api/chat/delete":
                    return self._send_json({"ok": ctx.chat.delete_thread(body.get("id", ""))})
                if path == "/api/chat/memory/ingest":
                    return self._send_json(ctx.chat.memory_ingest(body.get("text", "")))

                # Code Studio
                if path == "/api/code/file":
                    return self._send_json(ctx.code.write_file(body.get("path", ""), body.get("content", "")))
                if path == "/api/code/create":
                    return self._send_json(ctx.code.create_entry(body.get("path", ""), bool(body.get("is_dir", False))))
                if path == "/api/code/delete":
                    return self._send_json(ctx.code.delete_entry(body.get("path", "")))
                if path == "/api/code/rename":
                    return self._send_json(ctx.code.rename_entry(body.get("old_path", ""), body.get("new_path", "")))
                if path == "/api/code/terminal":
                    return self._send_json(ctx.code.run_command(body.get("command", ""), int(body.get("timeout", 45))))
                if path == "/api/code/git/commit":
                    return self._send_json(ctx.code.git_commit(body.get("message", "")))
                if path == "/api/code/plan":
                    return self._send_json(ctx.code.save_plan(body.get("content", "")))
                if path == "/api/code/test":
                    return self._send_json(ctx.code.run_tests(body.get("command", "")))
                if path == "/api/code/lint":
                    return self._send_json(ctx.code.run_lint())
                if path == "/api/code/deploy":
                    return self._send_json(ctx.code.run_deploy(body.get("target", "build_wheel"), body.get("command", "")))

                def _run_governed(mode_name: str, task_name: str, fn):
                    snap = PolicySnapshot.compile(ctx.cfg, body)
                    ctx.governor.admit(mode_name, task_name, body, snap)
                    jid = ctx.jobs.create(mode_name, task_name, snap, body)
                    ctx.jobs.transition(jid, "RUNNING")
                    try:
                        res = fn()
                        ctx.jobs.transition(jid, "VERIFYING")
                        asset = res.get("asset") if isinstance(res, dict) else None
                        checks = {"output_ok": bool(res.get("ok", True))}
                        if asset and asset.get("meta", {}).get("mask_leakage") is not None:
                            checks["zero_mask_drift"] = float(asset["meta"]["mask_leakage"]) == 0.0
                        qr = QualityReport(
                            hard_checks=checks,
                            metrics={"elapsed_s": asset["meta"].get("elapsed_s") if asset else 0.0},
                        ).evaluate()
                        ctx.jobs.transition(jid, "SUCCEEDED", artifact_id=asset["id"] if asset else None, quality_report=qr)
                        if isinstance(res, dict):
                            res["job_id"] = jid
                            res["policy_hash"] = snap.policy_hash
                            res["quality_report"] = asdict(qr)
                        return self._send_json(res)
                    except Exception as exc:
                        ctx.jobs.transition(jid, "FAILED", error=str(exc))
                        raise

                if path.startswith("/api/v1/jobs/") and path.endswith("/cancel"):
                    jid = path.split("/")[-2]
                    return self._send_json(ctx.jobs.cancel(jid))

                # Image Studio
                if path == "/api/image/generate":
                    return _run_governed("image", "generate", lambda: ctx.image.generate(body))
                if path == "/api/image/edit":
                    return _run_governed("image", "edit", lambda: ctx.image.edit_image(body))
                if path == "/api/image/upscale":
                    return _run_governed("image", "upscale", lambda: ctx.image.upscale_image(body))
                if path == "/api/image/batch":
                    return _run_governed("image", "batch", lambda: ctx.image.generate_batch(body))
                if path == "/api/image/upload":
                    return self._send_json(ctx.image.upload_image(body.get("data_url", ""), body.get("filename", "upload.png")))
                if path == "/api/image/cache/prune":
                    return self._send_json(ctx.image.prune_cache(int(body.get("keep_latest", 2))))

                # Video Studio
                if path == "/api/video/generate":
                    return _run_governed("video", "generate", lambda: ctx.video.generate(body))

                # Audio Studio
                if path == "/api/audio/music":
                    return _run_governed("audio", "music", lambda: ctx.audio.generate_music(body))
                if path == "/api/audio/sfx":
                    return _run_governed("audio", "sfx", lambda: ctx.audio.generate_sfx(body))
                if path == "/api/audio/tts":
                    return _run_governed("audio", "tts", lambda: ctx.audio.generate_tts(body))
                if path == "/api/audio/process":
                    return _run_governed("audio", "process", lambda: ctx.audio.process_audio(body))
                if path == "/api/audio/mix":
                    return _run_governed("audio", "mix", lambda: ctx.audio.mix_tracks(body))
                if path == "/api/audio/stitch":
                    return _run_governed("audio", "stitch", lambda: ctx.audio.stitch_tracks(body))
                if path == "/api/audio/modal":
                    return _run_governed("audio", "modal", lambda: ctx.audio.generate_modal(body))

                # Local Model Registry
                if path == "/api/models/scan":
                    return self._send_json(ctx.registry.summary(force=True))
                if path == "/api/models/select":
                    kind = body.get("kind", "")
                    mid = body.get("model_id", "")
                    if kind:
                        ctx.cfg.update({"selected_models": {kind: mid}})
                        if kind == "image":
                            m = ctx.registry.selected("image")
                            if m:
                                ctx.cfg.update({"image_model_dir": m.path})
                    return self._send_json({"ok": True, "summary": ctx.registry.summary(force=False)})
                if path == "/api/models/download":
                    return self._send_json(ctx.registry.download(body.get("catalog_id", "")))
                if path == "/api/models/llm/start":
                    return self._send_json(
                        ctx.registry.start_llm(
                            body.get("model_id", ""),
                            body.get("mode", "auto"),
                            body.get("thinking", "auto"),
                            body.get("max_vram_gb"),
                            body.get("max_ram_gb"),
                        )
                    )
                if path == "/api/models/recommend":
                    return self._send_json(ctx.registry.recommend_for_task(body.get("task", "")))

                # Voice Studio (Neural Voiceover, Voice Changer, STT)
                if path == "/api/voice/upload":
                    return self._send_json(ctx.voice.upload_audio(body.get("data_url", ""), body.get("filename", "recording.wav")))
                if path == "/api/voice/preview_script":
                    return self._send_json(ctx.voice.preview_script(body))
                if path == "/api/voice/voiceover":
                    return self._send_json(ctx.voice.voiceover(body))
                if path == "/api/voice/change":
                    return self._send_json(ctx.voice.change_voice(body))
                if path == "/api/voice/transcribe":
                    return self._send_json(ctx.voice.transcribe(body))

                # 3D Model Studio
                if path == "/api/3d/generate":
                    return _run_governed("3d", "generate", lambda: ctx.model3d.generate(body))
                if path == "/api/3d/from_image":
                    return _run_governed("3d", "from_image", lambda: ctx.model3d.generate_from_image(body))
                if path == "/api/3d/remesh":
                    return _run_governed("3d", "remesh", lambda: ctx.model3d.remesh(body))
                if path == "/api/3d/texture":
                    return _run_governed("3d", "texture", lambda: ctx.model3d.apply_texture(body))
                if path == "/api/3d/bake":
                    return _run_governed("3d", "bake", lambda: ctx.model3d.bake_maps(body))
                if path == "/api/3d/validate":
                    return self._send_json(ctx.model3d.validate_mesh(body))
                if path == "/api/3d/lod":
                    return _run_governed("3d", "lod", lambda: ctx.model3d.generate_lods(body))

                # Assets
                if path == "/api/assets/delete":
                    return self._send_json({"ok": ctx.assets.delete(body.get("id", ""))})

                self._send_json({"ok": False, "error": f"Unknown endpoint: {path}"}, 404)
            except AdmissionError as exc:
                self._send_json({"ok": False, "error": str(exc), "category": "admission_rejected"}, 400)
            except ModelRequiredError as exc:
                self._send_json(exc.to_dict(), 409)
            except Exception as exc:
                self._send_json(
                    {"ok": False, "error": str(exc), "trace": traceback.format_exc()[-1000:]},
                    500,
                )

    server = ThreadingHTTPServer((cfg.host, cfg.port), StudioHandler)
    server.daemon_threads = True
    server.studio_ctx = ctx  # type: ignore[attr-defined]
    return server
