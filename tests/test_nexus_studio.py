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
        _, m = self._post(
            "/api/audio/music",
            {"prompt": "synthwave", "mood": "cyberpunk", "key": "Am", "bpm": 120, "duration_s": 2.0},
        )
        self.assertTrue(m["ok"])
        _, s = self._post("/api/audio/sfx", {"sfx_type": "laser", "duration_s": 0.5})
        self.assertTrue(s["ok"])
        _, fx = self._post(
            "/api/audio/process",
            {"asset_id": m["asset"]["id"], "speed": 1.1, "gain_db": -2, "lowpass": True},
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
        _, m1 = self._post("/api/audio/music", {"mood": "lofi", "duration_s": 2.0})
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


if __name__ == "__main__":
    unittest.main()
