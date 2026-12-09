"""End-to-end automated test suite for Nexus Code (nexus-studio)."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

from nexus_studio.config import StudioConfig
from nexus_studio.server import create_server


class NexusStudioEndToEndTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        root = Path(cls._tmp.name)
        cls.workspace = root / "ws"
        cls.workspace.mkdir()
        (cls.workspace / "hello.py").write_text("print('hello nexus')\n", encoding="utf-8")

        cfg = StudioConfig.load(data_dir=str(root / "data"), workspace_dir=str(cls.workspace))
        cfg.host = "127.0.0.1"
        cfg.port = 0  # OS-assigned ephemeral port
        cls.server = create_server(cfg)
        cls.port = cls.server.server_address[1]
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        if hasattr(cls.server, "studio_ctx"):
            cls.server.studio_ctx.chat.close()
        try:
            cls._tmp.cleanup()
        except PermissionError:
            pass

    def _get(self, path: str):
        with urllib.request.urlopen(f"{self.base}{path}", timeout=15) as r:
            return r.status, json.loads(r.read().decode("utf-8"))

    def _post(self, path: str, payload: dict):
        req = urllib.request.Request(
            f"{self.base}{path}",
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read().decode("utf-8"))

    def test_01_health_and_system(self) -> None:
        st, data = self._get("/api/health")
        self.assertEqual(st, 200)
        self.assertTrue(data["ok"])
        st2, sys_data = self._get("/api/system")
        self.assertEqual(st2, 200)
        self.assertIn("telemetry", sys_data)
        self.assertIn("providers", sys_data)

    def test_02_frontend_index_served(self) -> None:
        with urllib.request.urlopen(f"{self.base}/", timeout=10) as r:
            html = r.read().decode("utf-8")
            self.assertEqual(r.status, 200)
            self.assertIn("Nexus Code", html)

    def test_03_code_ide_crud_search_terminal(self) -> None:
        _, tree = self._get("/api/code/tree")
        self.assertTrue(any(n["name"] == "hello.py" for n in tree["tree"]))

        _, f = self._get("/api/code/file?path=hello.py")
        self.assertIn("hello nexus", f["content"])

        _, wr = self._post("/api/code/file", {"path": "sub/demo.txt", "content": "nexus studio test"})
        self.assertTrue(wr["ok"])

        _, sr = self._get("/api/code/search?q=nexus%20studio")
        self.assertTrue(any(m["path"] == "sub/demo.txt" for m in sr["matches"]))

        _, term = self._post("/api/code/terminal", {"command": "echo NEXUS_OK"})
        self.assertTrue(term["ok"])
        self.assertIn("NEXUS_OK", term["stdout"])

    def test_04_chat_threads_and_offline_stream(self) -> None:
        _, th = self._post("/api/chat/threads", {"title": "Test Thread"})
        tid = th["id"]
        req = urllib.request.Request(
            f"{self.base}/api/chat/stream",
            data=json.dumps({"thread_id": tid, "message": "Hello!"}).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=15) as r:
            body = r.read().decode("utf-8")
            self.assertIn("data:", body)

    def test_05_image_generate_and_edit(self) -> None:
        _, res = self._post(
            "/api/image/generate",
            {"prompt": "neon cyberpunk city", "width": 256, "height": 256, "procedural_only": True},
        )
        self.assertTrue(res["ok"])
        aid = res["asset"]["id"]
        _, ed = self._post(
            "/api/image/edit",
            {"asset_id": aid, "filters": {"brightness": 1.15, "contrast": 1.1}},
        )
        self.assertTrue(ed["ok"])

    def test_06_video_generate(self) -> None:
        import urllib.error

        # Default native_video mode must strictly require a diffusers neural video model (HTTP 409 if missing)
        _, summary = self._get("/api/models")
        if not summary["tools"]["video.native"]["ready"]:
            with self.assertRaises(urllib.error.HTTPError) as ctx_err:
                self._post("/api/video/generate", {"prompt": "sunset clouds", "generation_mode": "native_video"})
            self.assertEqual(ctx_err.exception.code, 409)

        # Explicit storyboard_preview mode renders keyframe sequence
        _, res = self._post(
            "/api/video/generate",
            {"prompt": "sunset clouds", "generation_mode": "storyboard_preview", "motion": "zoom_in", "fps": 8, "duration_s": 1.0, "width": 256, "height": 256, "use_ai_keyframe": False},
        )
        self.assertTrue(res["ok"])
        self.assertGreaterEqual(res["asset"]["meta"]["frames"], 8)

    def test_07_audio_music_sfx_and_dsp(self) -> None:
        import urllib.error

        # Default neural_music mode strictly requires a neural music model (HTTP 409 if missing)
        _, summary = self._get("/api/models")
        if not summary["tools"]["audio.neural_music"]["ready"]:
            with self.assertRaises(urllib.error.HTTPError) as ctx_err:
                self._post("/api/audio/music", {"prompt": "synthwave", "generation_mode": "neural_music"})
            self.assertEqual(ctx_err.exception.code, 409)

        _, m = self._post(
            "/api/audio/music",
            {"generation_mode": "procedural_synth", "prompt": "synthwave", "mood": "cyberpunk", "key": "Am", "bpm": 120, "duration_s": 2.0},
        )
        self.assertTrue(m["ok"])
        _, s = self._post("/api/audio/sfx", {"sfx_type": "laser", "duration_s": 0.5})
        self.assertTrue(s["ok"])
        _, fx = self._post(
            "/api/audio/process",
            {"asset_id": m["asset"]["id"], "speed": 1.1, "gain_db": -2, "lowpass": True, "fade_s": 0.2},
        )
        self.assertTrue(fx["ok"])

    def test_08_model3d_glb_and_obj(self) -> None:
        import urllib.error

        # Default neural_3d mode must strictly require a local/cloud neural 3D model (HTTP 409 if missing)
        _, summary = self._get("/api/models")
        if not summary["tools"]["3d.neural"]["ready"]:
            with self.assertRaises(urllib.error.HTTPError) as ctx_err:
                self._post("/api/3d/generate", {"prompt": "glass cup", "generation_mode": "neural_3d"})
            self.assertEqual(ctx_err.exception.code, 409)

        # Explicit parametric mode generates procedural GLB + OBJ
        _, res = self._post(
            "/api/3d/generate",
            {"generation_mode": "parametric", "prompt": "sci-fi spaceship", "preset": "spaceship", "color": "#38bdf8", "twist": 0.2},
        )
        self.assertTrue(res["ok"])
        self.assertGreater(res["asset"]["meta"]["triangles"], 10)
        self.assertIn("preview_mesh", res)
        # Verify binary GLB magic header ("glTF")
        with urllib.request.urlopen(f"{self.base}{res['asset']['url']}", timeout=10) as r:
            magic = r.read(4)
            self.assertEqual(magic, b"glTF")

    def test_09_local_models_registry_and_gating(self) -> None:
        _, summary = self._get("/api/models")
        self.assertIn("models", summary)
        self.assertIn("tools", summary)
        kinds = {m["kind"] for m in summary["models"]}
        self.assertIn("image", kinds)
        self.assertIn("depth", kinds)
        self.assertTrue(summary["tools"]["image.generate"]["ready"])
        self.assertTrue(summary["tools"]["3d.from_image"]["ready"])

    def test_10_voice_script_voiceover_changer_and_stt_gating(self) -> None:
        script = "Narrator: Hello world! [pause 500ms]\n[breath] [speed 1.1] Pause test."
        _, prev = self._post("/api/voice/preview_script", {"script": script})
        self.assertGreaterEqual(prev["speech_segments"], 2)
        self.assertGreaterEqual(prev["pause_ms_total"], 500)

        # Without a neural TTS model, voiceover must strictly return HTTP 409 unless allow_system_fallback=True
        import urllib.error

        _, summary = self._get("/api/models")
        if not summary["tools"]["voice.neural_tts"]["ready"]:
            with self.assertRaises(urllib.error.HTTPError) as ctx_err:
                self._post("/api/voice/voiceover", {"script": script, "voice_id": "system:sapi"})
            self.assertEqual(ctx_err.exception.code, 409)

        _, vo = self._post("/api/voice/voiceover", {"script": script, "voice_id": "system:sapi", "allow_system_fallback": True})
        self.assertTrue(vo["ok"])
        self.assertIn("srt_url", vo["asset"]["meta"])

        _, vc = self._post("/api/voice/change", {"asset_id": vo["asset"]["id"], "preset": "robot"})
        self.assertTrue(vc["ok"])
        self.assertEqual(vc["asset"]["meta"]["preset"], "robot")

        # If no local Whisper model is installed, /api/voice/transcribe must return HTTP 409 model_required
        _, summary = self._get("/api/models")
        if not summary["tools"]["voice.stt"]["ready"]:
            import urllib.error

            with self.assertRaises(urllib.error.HTTPError) as ctx_err:
                self._post("/api/voice/transcribe", {"asset_id": vo["asset"]["id"]})
            self.assertEqual(ctx_err.exception.code, 409)
            body = json.loads(ctx_err.exception.read().decode("utf-8"))
            self.assertTrue(body.get("model_required"))

    def test_11_image_to_3d_real_dpt_midas(self) -> None:
        _, img = self._post(
            "/api/image/generate",
            {"prompt": "mountain relief", "width": 256, "height": 256, "procedural_only": True},
        )
        _, m3d = self._post(
            "/api/3d/from_image",
            {"asset_id": img["asset"]["id"], "resolution": 32, "depth_scale": 0.5},
        )
        self.assertTrue(m3d["ok"])
        self.assertEqual(m3d["asset"]["meta"]["preset"], "depth_relief")
        self.assertGreater(m3d["asset"]["meta"]["triangles"], 100)

    def test_12_3d_remesh_texture_and_bake(self) -> None:
        _, base = self._post("/api/3d/generate", {"generation_mode": "parametric", "preset": "crystal", "color": "#38bdf8"})
        base_id = base["asset"]["id"]
        base_tris = base["asset"]["meta"]["triangles"]

        # 1. Subdivide Remesh (4x triangles)
        _, sub = self._post("/api/3d/remesh", {"asset_id": base_id, "mode": "subdivide", "levels": 1, "smooth_iters": 1})
        self.assertTrue(sub["ok"])
        self.assertEqual(sub["asset"]["meta"]["triangles"], base_tris * 4)

        # 2. Voxel Retopo Remesh
        _, vox = self._post("/api/3d/remesh", {"asset_id": sub["asset"]["id"], "mode": "voxel", "voxel_size": 0.18})
        self.assertTrue(vox["ok"])
        self.assertGreater(vox["asset"]["meta"]["triangles"], 0)

        # 3. UV Texturing (embeds PNG into GLB)
        _, tex = self._post("/api/3d/texture", {"asset_id": base_id, "uv_mode": "box", "style": "scifi_panel"})
        self.assertTrue(tex["ok"])
        self.assertIn("texture_url", tex["asset"]["meta"])

        # 4. PBR Map Baking (Normal, AO, Height, Roughness)
        _, baked = self._post("/api/3d/bake", {"asset_id": base_id, "resolution": 256, "uv_mode": "box"})
        self.assertTrue(baked["ok"])
        for k in ("normal", "ao", "height", "roughness"):
            self.assertIn(k, baked["maps"])

    def test_13_code_plan_lint_deploy_and_upscale(self) -> None:
        _, plan = self._get("/api/code/plan")
        self.assertIn("Engineering Plan", plan["content"])
        _, saved = self._post("/api/code/plan", {"content": "# Plan\n- [x] Done\n"})
        self.assertTrue(saved["ok"])

        _, lint = self._post("/api/code/lint", {})
        self.assertTrue(lint["ok"])
        self.assertGreaterEqual(lint["checked_files"], 1)

        _, dep = self._post("/api/code/deploy", {"target": "scaffold_docker"})
        self.assertTrue(dep["ok"])
        self.assertIn("Dockerfile", dep["stdout"])

        _, img = self._post("/api/image/generate", {"prompt": "skyline", "width": 256, "height": 256, "procedural_only": True})
        _, up = self._post("/api/image/upscale", {"asset_id": img["asset"]["id"], "factor": 2.0})
        self.assertTrue(up["ok"])
        self.assertEqual(up["asset"]["meta"]["width"], 512)

    def test_14_local_cloud_routing_config(self) -> None:
        _, cfg_res = self._post("/api/config", {"execution_modes": {"llm": "auto", "image": "local"}})
        self.assertTrue(cfg_res["ok"])
        self.assertEqual(cfg_res["config"]["execution_modes"]["llm"], "auto")
        _, summary = self._get("/api/models")
        self.assertEqual(summary["execution_modes"]["llm"], "auto")

    def test_15_platform_core_jobs_governor_and_cas(self) -> None:
        import urllib.error

        # Admission rejection on out-of-envelope dimensions (> 2048)
        with self.assertRaises(urllib.error.HTTPError) as ctx_err:
            self._post("/api/image/generate", {"prompt": "huge", "width": 4096, "height": 4096, "procedural_only": True})
        self.assertEqual(ctx_err.exception.code, 400)

        # Valid governed job records SHA-256 CAS hash, policy_hash, QualityReport, and lineage
        _, img = self._post("/api/image/generate", {"prompt": "cas check", "width": 256, "height": 256, "procedural_only": True})
        self.assertIn("job_id", img)
        self.assertIn("policy_hash", img)
        self.assertTrue(img["quality_report"]["accepted"])
        self.assertEqual(len(img["asset"]["content_hash"]), 64)

        _, ver = self._get(f"/api/assets/verify?id={img['asset']['id']}")
        self.assertTrue(ver["ok"])

        _, up = self._post("/api/image/upscale", {"asset_id": img["asset"]["id"], "factor": 2.0})
        _, lin = self._get(f"/api/assets/lineage?id={up['asset']['id']}")
        self.assertEqual(len(lin["lineage"]), 2)

        _, jobs = self._get("/api/v1/jobs")
        self.assertGreaterEqual(len(jobs["jobs"]), 2)

    def test_16_zero_drift_mask_compositing(self) -> None:
        import base64
        import io
        from PIL import Image

        _, img = self._post("/api/image/generate", {"prompt": "mask base", "width": 128, "height": 128, "procedural_only": True})
        # Create a half-image RGBA mask (left half painted, right half transparent)
        mask = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
        for y in range(128):
            for x in range(64):
                mask.putpixel((x, y), (0, 255, 255, 255))
        buf = io.BytesIO()
        mask.save(buf, format="PNG")
        data_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

        _, ed = self._post("/api/image/edit", {
            "asset_id": img["asset"]["id"],
            "mask_data_url": data_url,
            "filters": {"brightness": 1.4},
        })
        self.assertTrue(ed["ok"])
        self.assertEqual(ed["asset"]["meta"]["mask_leakage"], 0.0)
        self.assertTrue(ed["quality_report"]["hard_checks"]["zero_mask_drift"])

    def test_17_v020_total_overhaul(self) -> None:
        # 1. Code AST Symbols
        self._post("/api/code/file", {"path": "sample_ast.py", "content": "class Engine:\n    def run(self):\n        return 1\n"})
        _, sym = self._get("/api/code/symbols?path=sample_ast.py")
        names = [s["name"] for s in sym["symbols"]]
        self.assertIn("Engine", names)
        self.assertIn("run", names)

        # 2. Image 2x Batch Variations
        _, batch = self._post("/api/image/batch", {"prompt": "batch test", "count": 2, "width": 128, "height": 128, "procedural_only": True})
        self.assertTrue(batch["ok"])
        self.assertEqual(batch["count"], 2)

        # 3. Audio 2-Track Mixer + Loop Crossfade
        _, m1 = self._post("/api/audio/music", {"generation_mode": "procedural_synth", "mood": "lofi", "duration_s": 2.0})
        _, m2 = self._post("/api/audio/sfx", {"sfx_type": "chime", "duration_s": 1.0})
        _, mixed = self._post("/api/audio/mix", {"asset_a_id": m1["asset"]["id"], "asset_b_id": m2["asset"]["id"], "loop_crossfade_s": 0.2})
        self.assertTrue(mixed["ok"])

        # 4. 3D Mesh Validator & Auto-LOD (LOD0/LOD1/LOD2)
        _, mesh = self._post("/api/3d/generate", {"generation_mode": "parametric", "preset": "castle_tower"})
        _, val = self._post("/api/3d/validate", {"asset_id": mesh["asset"]["id"]})
        self.assertTrue(val["ok"])
        self.assertIn("bounds_m", val)
        _, lods = self._post("/api/3d/lod", {"asset_id": mesh["asset"]["id"]})
        self.assertTrue(lods["ok"])
        self.assertEqual(set(lods["lods"].keys()), {"lod0", "lod1", "lod2"})

        # 5. Unified Project ZIP Bundle Export (verify PK zip magic)
        with urllib.request.urlopen(f"{self.base}/api/assets/export_bundle", timeout=20) as r:
            self.assertEqual(r.read(2), b"PK")

    def test_18_v030_physics_rnd_and_optimizations(self) -> None:
        # 1. Physics R&D v2: Modal acoustic synthesizer (string f0 ~ 108.79 Hz)
        _, mod = self._post("/api/audio/modal", {"modes": 16, "duration_s": 2.0, "string_L_m": 0.65, "string_T_N": 80.0, "string_mu": 0.004})
        self.assertTrue(mod["ok"])
        self.assertAlmostEqual(mod["asset"]["meta"]["fundamental_hz"], 108.79, places=1)

        # 2. Physics R&D v2: Welded Mobius strip topological invariants (Euler chi = 0, orientation_conflict = True)
        _, mob = self._post("/api/3d/generate", {"generation_mode": "parametric", "preset": "mobius"})
        _, val = self._post("/api/3d/validate", {"asset_id": mob["asset"]["id"]})
        self.assertEqual(val["euler_characteristic"], 0)
        self.assertTrue(val["orientation_conflict"])

        # 3. Incremental Code Lint & Symbol cache hits
        _, lint1 = self._post("/api/code/lint", {})
        _, lint2 = self._post("/api/code/lint", {})
        self.assertTrue(lint1["ok"] and lint2["ok"])
        self.assertGreaterEqual(lint2["cached_skips"], lint1["checked_files"])

    def test_19_v040_neural_bridge_and_natural_transitions(self) -> None:
        import numpy as np
        import torch
        from torch import nn
        from PIL import Image
        from nexus_studio import __version__
        from nexus_studio.neural_bridge import accelerate_studio_model, get_bridge_telemetry
        from nexus_studio.engines.audio_engine import equal_power_crossfade
        from nexus_studio.engines.video_engine import temporal_cosine_dissolve
        from nexus_studio.engines.model3d_engine import _laplacian_smooth, _make_sphere, _taubin_smooth

        self.assertEqual(__version__, "0.6.8")

        # 1. Universal Neural Bridge compresses PyTorch neural backbone while preserving >0.985 cosine similarity
        class _DummyBackbone(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.to_q = nn.Linear(256, 256)
                self.ff1 = nn.Linear(256, 1024)
                self.ff2 = nn.Linear(1024, 256)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                dt = x.dtype
                return x + self.ff2(torch.nn.functional.silu(self.ff1(self.to_q(x)))).to(dt)

        torch.manual_seed(77)
        net = _DummyBackbone().eval()
        with torch.no_grad():
            for m_lin in (net.to_q, net.ff1, net.ff2):
                m_lin.weight.normal_(0.0, 0.02)
                m_lin.bias.zero_()
            net.ff1.weight[:, 7] *= 14.0
        x = torch.randn(4, 256)
        with torch.no_grad():
            ref = net(x).float()
        acc_net, info = accelerate_studio_model(
            net, self.server.studio_ctx.cfg, spec="ultra:hq", modality="audio", model_id="unit_test_backbone", device="cpu"
        )
        self.assertGreater(info["compression_ratio"], 4.0)
        self.assertEqual(info["outlier_cols"], 16)
        with torch.no_grad():
            out = acc_net(x.to(torch.bfloat16)).float()
        cos = torch.nn.functional.cosine_similarity(ref.flatten(), out.flatten(), dim=0).item()
        self.assertGreater(cos, 0.985)
        self.assertGreaterEqual(get_bridge_telemetry()["accelerated_count"], 1)

        # 2. Equal-power raised-cosine crossfade preserves constant power & /api/audio/stitch works end-to-end
        ones_a = np.ones(4410, dtype=np.float32)
        ones_b = np.ones(4410, dtype=np.float32)
        stitched_sig = equal_power_crossfade(ones_a, ones_b, 1000)
        self.assertEqual(len(stitched_sig), 8820 - 1000)
        # At midpoint of equal-power crossfade of uncorrelated signals, gain_a^2 + gain_b^2 == 1.0
        _, t1 = self._post("/api/audio/music", {"generation_mode": "procedural_synth", "mood": "ambient", "duration_s": 2.0})
        _, t2 = self._post("/api/audio/music", {"generation_mode": "procedural_synth", "mood": "cinematic", "duration_s": 2.0})
        _, st = self._post("/api/audio/stitch", {"asset_a_id": t1["asset"]["id"], "asset_b_id": t2["asset"]["id"], "crossfade_s": 0.4})
        self.assertTrue(st["ok"])
        self.assertEqual(st["asset"]["meta"]["crossfade_curve"], "equal_power_cosine")
        self.assertAlmostEqual(st["asset"]["meta"]["duration_s"], 3.6, delta=0.15)

        # 3. Natural Voiceover with room tone + asymmetric lookahead music ducking
        _, vo = self._post("/api/voice/voiceover", {
            "script": "Hello studio! [pause 400ms] Natural transition test.",
            "voice_id": "system:sapi",
            "allow_system_fallback": True,
            "bg_asset_id": t1["asset"]["id"],
            "crossfade_ms": 28,
        })
        self.assertTrue(vo["ok"])

        # 4. Temporal cosine video dissolve creates smooth intermediate blends
        fa = [Image.new("RGB", (64, 64), (0, 0, 0)) for _ in range(8)]
        fb = [Image.new("RGB", (64, 64), (200, 200, 200)) for _ in range(8)]
        dissolved = temporal_cosine_dissolve(fa, fb, overlap_frames=3)
        self.assertEqual(len(dissolved), 13)
        mid_luma = dissolved[6].getpixel((32, 32))[0]
        self.assertTrue(70 <= mid_luma <= 130)

        # 5. Volume-preserving Taubin 3D smoothing prevents shrinkage unlike Laplacian smoothing
        sv, sf = _make_sphere(1.0, lat=14, lon=20)
        r_orig = float(np.linalg.norm(sv, axis=1).mean())
        v_lap = _laplacian_smooth(sv, sf, iters=6, lam=0.45)
        v_tau = _taubin_smooth(sv, sf, iters=6, lam=0.50, mu=-0.53)
        r_lap = float(np.linalg.norm(v_lap, axis=1).mean())
        r_tau = float(np.linalg.norm(v_tau, axis=1).mean())
        self.assertLess(abs(r_tau - r_orig), abs(r_lap - r_orig) * 0.25)

    def test_20_v050_model_aware_speed_and_vram(self) -> None:
        from nexus_studio import __version__
        from nexus_studio.models import LocalModel
        from nexus_studio.neural_bridge import resolve_studio_spec

        self.assertEqual(__version__, "0.6.8")
        reg = self.server.studio_ctx.registry
        reg.hw = {"vram_total_gb": 16.0, "ram_total_gb": 32.0}

        # 1. Oversized 38 GB MoE (e.g. Qwen4-35B-A3B) fits via hybrid VRAM+RAM offload
        moe = LocalModel(
            id="gguf:qwen4-35b-a3b", kind="llm", name="Qwen4-35B-A3B-Uncensored-i1-Q5_K_M",
            path="Qwen4-35B-A3B.gguf", size_gb=38.07, backend="nexus-simple+llama.cpp",
            min_vram_gb=4.0, min_ram_gb=16.0,
        )
        reg._fit(moe)
        self.assertTrue(moe.fits)
        self.assertIn("hybrid", moe.fit_reason)

        # 2. Launch flags: economy vs performance vs balanced
        m_eco, args_eco = reg.build_llm_launch_args(moe, mode="economy", free_vram_gb=15.0)
        self.assertEqual(m_eco, "economy")
        self.assertIn("--fit-device-limit", args_eco)
        self.assertIn("q4_0", args_eco)
        self.assertIn("--no-warmup", args_eco)
        self.assertNotIn("--cache-reuse", args_eco)
        self.assertIn("--reasoning-budget", args_eco)

        m_perf, args_perf = reg.build_llm_launch_args(moe, mode="auto", free_vram_gb=15.0, thinking="off")
        self.assertEqual(m_perf, "performance")
        self.assertIn("--fit", args_perf)
        self.assertIn("--fit-device-limit", args_perf)
        self.assertIn("q8_0", args_perf)
        self.assertIn("--reasoning", args_perf)

        m_co, args_co = reg.build_llm_launch_args(moe, mode="auto", free_vram_gb=6.0)
        self.assertEqual(m_co, "economy")
        self.assertIn("--fit-device-limit", args_co)

        dense = LocalModel(
            id="lms:bonsai-27b", kind="llm", name="Ternary-Bonsai-2-27B-PQ2_0",
            path="bonsai.gguf", size_gb=6.71, backend="nexus-simple+lmstudio",
        )
        m_bal, args_bal = reg.build_llm_launch_args(dense, mode="auto", free_vram_gb=15.0)
        self.assertEqual(m_bal, "balanced")
        self.assertIn("-ngl", args_bal)
        self.assertIn("q8_0", args_bal)
        self.assertIn("ngram-simple", args_bal)

        q3_dense = LocalModel(
            id="lms:qwen3-8b", kind="llm", name="Qwen3-8B-Q4_K_M",
            path="qwen3-8b-q4_k_m.gguf", size_gb=4.68, backend="nexus-simple+lmstudio",
        )
        m_q3, args_q3 = reg.build_llm_launch_args(q3_dense, mode="auto", free_vram_gb=15.0)
        self.assertEqual(m_q3, "balanced")
        self.assertIn("q4_0", args_q3)
        self.assertIn("--cache-reuse", args_q3)
        self.assertIn("ngram-simple", args_q3)

        # 3. Dynamic physical CPU core topology detection (no hardcoded //2)
        import os
        t_dec, t_bat = reg._physical_cpu_cores()
        logical = os.cpu_count() or 4
        self.assertGreaterEqual(t_dec, 1)
        self.assertLessEqual(t_dec, t_bat)
        self.assertLessEqual(t_bat, logical)

        # 4. Free-VRAM-aware resolve_studio_spec steps down to nano:hq when < 5 GB free
        spec_tight = resolve_studio_spec(self.server.studio_ctx.cfg, size_bytes=600 * 1024 * 1024, free_vram_gb=3.2)
        self.assertEqual(spec_tight, "nano:hq")
        # 5. Giant 671B MoE (180 GB GGUF) fits via 3-tier VRAM+RAM+NVMe mmap streaming
        giant_moe = LocalModel(
            id="gguf:deepseek-r1-671b", kind="llm", name="DeepSeek-R1-671B-Ternary5",
            path="DeepSeek-R1-671B.gguf", size_gb=180.0, backend="nexus-simple+llama.cpp",
        )
        reg._fit(giant_moe)
        self.assertTrue(giant_moe.fits)
        self.assertIn("NVMe", giant_moe.fit_reason)
        m_g, args_g = reg.build_llm_launch_args(giant_moe, mode="auto", free_vram_gb=14.0)
        self.assertEqual(m_g, "economy")
        self.assertIn("--cpu-moe", args_g)
        self.assertIn("--mmap", args_g)


if __name__ == "__main__":
    unittest.main()
