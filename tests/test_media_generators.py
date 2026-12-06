"""Tests for commercial-safe image-generator, video-generator, and sound-generator modes."""
from __future__ import annotations

import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave

from nexus_simple import ConsoleThinkingObserver, NexusMemory, media_tools
from nexus_simple.local_llm import LocalLLMClient, LocalLLMReply


class MediaGeneratorsTests(unittest.TestCase):
    def test_image_generator_white_canvas_contours_memory_and_streaming(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "img_out"
            with NexusMemory(save_dir=tmp, embed_provider="hash_offline", use_bpcn=False) as mem:
                spec = {
                    "width": 128,
                    "height": 96,
                    "background": "#0f172a",
                    "save_sobel_contours": True,
                    "layers": [
                        {"id": "sky", "op": "gradient", "x": 0, "y": 0, "w": 128, "h": 60, "start_color": "#0369a1", "end_color": "#bae6fd"},
                        {"id": "sun", "op": "circle", "cx": 96, "cy": 28, "r": 14, "fill": "#facc15", "stroke": "#f59e0b", "stroke_width": 2},
                        {"id": "hull", "op": "rounded_rect", "x": 20, "y": 54, "w": 44, "h": 18, "radius": 4, "fill": "#ef4444"},
                        {"id": "badge", "op": "star", "cx": 30, "cy": 24, "outer_r": 9, "inner_r": 4, "fill": "#ffffff"},
                        {"id": "arc", "op": "bezier", "p0": [10, 82], "p1": [40, 68], "p2": [88, 92], "p3": [118, 76], "color": "#38bdf8", "width": 2},
                        {"id": "label", "op": "text", "x": 6, "y": 6, "text": "OK 1", "color": "#ffffff", "scale": 1},
                        {"id": "dot", "op": "pixels", "pixels": [[1, 1, "#00ff00"], [2, 1, "#00ff00"]]},
                    ],
                }
                events = []
                buf = io.StringIO()
                obs = ConsoleThinkingObserver(buf)
                for ev in mem.stream_image(spec=spec, output_dir=out_dir, stem="scene_v1", save_sobel_contours=True):
                    events.append(ev)
                    obs(ev)
                res = events[-1].meta["result"]

                img_bytes = Path(res["image_path"]).read_bytes()
                contour_bytes = Path(res["contour_image_path"]).read_bytes()
                self.assertTrue(img_bytes.startswith(b"\x89PNG\r\n\x1a\n"))
                self.assertTrue(contour_bytes.startswith(b"\x89PNG\r\n\x1a\n"))
                w, h = struct.unpack(">II", img_bytes[16:24])
                self.assertEqual((w, h), (128, 96))
                self.assertTrue(Path(res["contour_dataset_path"]).is_file())
                self.assertTrue(Path(res["sobel_contour_path"]).is_file())
                self.assertEqual(res["ops_executed"], 7)
                self.assertEqual(res["contour_dataset"]["initial_canvas"], "#ffffff")
                self.assertGreater(res["contour_dataset"]["contour_density"], 0.0)
                self.assertIn("[CONTOUR", buf.getvalue())
                self.assertIn("[RENDER", buf.getvalue())

                # Verify contour dataset was stored in BOTH Hot & Cold Memory for follow-up LLM edits
                ctx = mem.ask_context("Where is sun circle in scene_v1?")
                self.assertIn("sun(circle@", ctx.prompt_context)
                cold_hits = mem.search_cold("scene_v1 sun circle")
                self.assertTrue(any("96" in c["excerpt"] for c in cold_hits))

                # Also verify LLM-planned generation
                llm_spec = json.dumps({
                    "width": 64,
                    "height": 64,
                    "background": "#ffffff",
                    "layers": [{"id": "orb", "op": "circle", "cx": 32, "cy": 32, "r": 16, "fill": "#22c55e"}],
                })
                with patch.object(LocalLLMClient, "chat", return_value=LocalLLMReply(llm_spec, 30, 25, 2.0)):
                    res_llm = mem.generate_image("Green centered circle", output_dir=out_dir, stem="orb_llm")
                self.assertTrue(Path(res_llm["image_path"]).is_file())
                self.assertEqual(res_llm["contour_dataset"]["elements"][0]["id"], "orb")

    def test_video_generator_physics_keyframes_apng_and_avi(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "vid_out"
            with NexusMemory(embed_provider="hash_offline", use_bpcn=False) as mem:
                spec = {
                    "width": 64,
                    "height": 48,
                    "fps": 6,
                    "duration_s": 0.5,
                    "background": "#ffffff",
                    "objects": [
                        {"id": "ball", "op": "circle", "cx": 12, "cy": 12, "r": 6, "fill": "#ef4444", "velocity": [60, 40], "gravity": [0, 80], "bounce_bounds": True},
                        {"id": "slider", "op": "rect", "x": 4, "y": 38, "w": 10, "h": 4, "fill": "#0ea5e9", "keyframes": [{"t": 0.0, "x": 4}, {"t": 0.5, "x": 44, "easing": "ease_in_out"}]},
                        {"id": "satellite", "op": "circle", "cx": 32, "cy": 24, "r": 3, "fill": "#22c55e", "orbit": {"center_x": 32, "center_y": 24, "radius": 14, "omega": 6.28}},
                    ],
                }
                res = mem.generate_video(spec=spec, video_format="both", output_dir=out_dir, stem="bounce_clip")
                apng_bytes = Path(res["video_path"]).read_bytes()
                avi_bytes = Path(res["avi_path"]).read_bytes()
                self.assertTrue(apng_bytes.startswith(b"\x89PNG\r\n\x1a\n"))
                self.assertIn(b"acTL", apng_bytes)
                self.assertIn(b"fcTL", apng_bytes)
                self.assertTrue(avi_bytes.startswith(b"RIFF"))
                self.assertEqual(avi_bytes[8:12], b"AVI ")
                self.assertEqual(res["frame_count"], 3)
                self.assertTrue(Path(res["contour_image_path"]).is_file())
                self.assertGreaterEqual(len(res["contour_dataset"]["keyframes"]), 2)
                self.assertIn("[VIDEO CONTOUR DATASET bounce_clip]", res["context_record"])

    def test_sound_generator_dsp_contours_wav_and_effects(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "snd_out"
            with NexusMemory(embed_provider="hash_offline", use_bpcn=False) as mem:
                spec = {
                    "sample_rate": 16000,
                    "duration_s": 0.6,
                    "channels": 2,
                    "events": [
                        {"id": "kick", "op": "drum_kick", "start_s": 0.0, "duration_s": 0.18, "gain": 0.8},
                        {"id": "lead", "op": "fm", "note": "A4", "start_s": 0.05, "duration_s": 0.35, "gain": 0.6, "pan": -0.5, "adsr": [0.02, 0.05, 0.7, 0.1]},
                        {"id": "string", "op": "pluck", "note": "E5", "start_s": 0.2, "duration_s": 0.35, "gain": 0.5, "pan": 0.5},
                        {"id": "sweep", "op": "chirp", "freq_hz": 220, "freq_end_hz": 880, "start_s": 0.3, "duration_s": 0.2, "gain": 0.35},
                    ],
                    "effects": [
                        {"op": "lowpass", "cutoff_hz": 3200, "q": 0.7},
                        {"op": "echo", "delay_ms": 90, "feedback": 0.3, "mix": 0.25},
                        {"op": "saturate", "drive": 1.4},
                    ],
                }
                res = mem.generate_sound(spec=spec, output_dir=out_dir, stem="sfx_demo")
                wav_path = Path(res["audio_path"])
                self.assertTrue(wav_path.is_file())
                with wave.open(str(wav_path), "rb") as wf:
                    self.assertEqual(wf.getnchannels(), 2)
                    self.assertEqual(wf.getframerate(), 16000)
                    self.assertEqual(wf.getsampwidth(), 2)
                    self.assertGreater(wf.getnframes(), 8000)
                self.assertTrue(Path(res["contour_image_path"]).is_file())
                self.assertEqual(len(res["contour_dataset"]["envelope_bins_24"]), 24)
                self.assertGreater(res["rms"], 0.0)
                ctx = mem.ask_context("Check sfx_demo events")
                self.assertIn("sfx_demo", ctx.prompt_context)

    def test_media_tools_and_cli_subcommands(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "tool_out"
            with NexusMemory(embed_provider="hash_offline", use_bpcn=False) as mem:
                tools = media_tools(mem, output_dir=out_dir)
                spec_str = json.dumps({
                    "width": 48,
                    "height": 48,
                    "layers": [{"id": "dot", "op": "circle", "cx": 24, "cy": 24, "r": 10, "fill": "#3b82f6"}],
                })
                replies = [
                    LocalLLMReply(json.dumps({"tool": "image_generator", "arguments": {"spec_json": spec_str}}), 15, 10, 1.0),
                    LocalLLMReply("Rendered blue circle PNG with contour dataset.", 25, 10, 1.0),
                ]
                with patch.object(LocalLLMClient, "chat", side_effect=lambda *a, **k: replies.pop(0)):
                    res = mem.ask_with_tools("Draw a blue circle", tools=tools)
                self.assertEqual(len(res["tool_calls"]), 1)
                self.assertTrue((out_dir).is_dir())
                self.assertTrue(any(p.suffix == ".png" for p in out_dir.iterdir()))

            # CLI verification for sound-generator
            cli_spec = json.dumps({"sample_rate": 8000, "duration_s": 0.15, "events": [{"op": "sine", "note": "C4", "duration_s": 0.12}]})
            proc = subprocess.run(
                [
                    sys.executable, "-m", "nexus_simple.cli", "--no-bpcn",
                    "sound-generator", "--spec-json", cli_spec,
                    "--output-dir", str(Path(tmp) / "cli_audio"), "--stem", "ping",
                ],
                cwd=str(Path(__file__).resolve().parents[1]),
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            out_json = json.loads(proc.stdout)
            self.assertTrue(Path(out_json["audio_path"]).is_file())

    def test_image_and_video_3d_connectivity_matrix_and_diffusion(self):
        from nexus_simple.media import mat3_trs, smin_poly

        # Verify commercial-safe math primitives directly
        m = mat3_trs(tx=10.0, ty=-5.0, angle_deg=90.0, sx=2.0, sy=1.0, cx=0.0, cy=0.0)
        self.assertEqual(len(m), 3)
        self.assertAlmostEqual(m[0][2], 10.0, places=5)
        self.assertAlmostEqual(smin_poly(1.0, 1.0, 2.0), 0.5, places=5)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "img3d"
            with NexusMemory(save_dir=tmp, embed_provider="hash_offline", use_bpcn=False) as mem:
                spec = {
                    "width": 128,
                    "height": 128,
                    "background": "#f8fafc",
                    "lighting_3d": True,
                    "diffusion": {"enabled": True, "steps": 6, "strength": 0.30, "style": "fur", "seed": 7},
                    "layers": [
                        {"id": "torso", "op": "ellipse", "cx": 64, "cy": 82, "rx": 24, "ry": 20, "z": 0.8, "group": "pet", "smooth_k": 10, "fill": "#e59866"},
                        {"id": "head", "op": "circle", "cx": 64, "cy": 48, "r": 18, "z": 1.0, "group": "pet", "smooth_k": 10, "fill": "#f0b27a"},
                        {
                            "id": "ear_l",
                            "op": "polygon",
                            "points": [[48, 38], [42, 18], [58, 30]],
                            "transform": {"rotate_deg": -6, "cx": 50, "cy": 30},
                            "z": 0.9,
                            "group": "pet",
                            "smooth_k": 4,
                            "fill": "#d35400",
                        },
                        {"id": "collar", "op": "rounded_rect", "x": 48, "y": 60, "w": 32, "h": 6, "r": 3, "z": 1.2, "fill": "#c0392b"},
                    ],
                }
                res = mem.generate_image(spec=spec, output_dir=out_dir, stem="pet_3d", save_sobel_contours=True)
                self.assertTrue(res["lighting_3d"])
                self.assertTrue(res["diffusion_applied"])
                self.assertTrue(Path(res["image_path"]).is_file())
                self.assertIsNotNone(res["depth_map_path"])
                self.assertTrue(Path(res["depth_map_path"]).is_file())
                self.assertTrue(Path(res["contour_image_path"]).is_file())

                # Verify depth map PNG header & pet group metadata in contour dataset
                depth_bytes = Path(res["depth_map_path"]).read_bytes()
                self.assertTrue(depth_bytes.startswith(b"\x89PNG\r\n\x1a\n"))
                w, h = struct.unpack(">II", depth_bytes[16:24])
                self.assertEqual((w, h), (128, 128))
                groups = {e.get("group") for e in res["contour_dataset"]["elements"] if e.get("group")}
                self.assertIn("pet", groups)

                # Video 3D + temporally coherent diffusion
                vspec = {
                    "width": 64,
                    "height": 64,
                    "fps": 10,
                    "duration_s": 0.3,
                    "background": "#f1f5f9",
                    "lighting_3d": True,
                    "diffusion": {"enabled": True, "steps": 3, "strength": 0.20, "style": "painterly", "seed": 5},
                    "objects": [
                        {"id": "orb", "op": "circle", "x": 16, "y": 32, "vx": 90, "r": 10, "z": 1.0, "group": "blob", "smooth_k": 6, "fill": "#0ea5e9"},
                        {"id": "halo", "op": "circle", "x": 48, "y": 32, "vx": -90, "r": 8, "z": 0.9, "group": "blob", "smooth_k": 6, "fill": "#38bdf8"},
                    ],
                }
                vres = mem.generate_video(spec=vspec, video_format="apng", output_dir=out_dir, stem="blob_3d")
                self.assertTrue(vres["lighting_3d"])
                self.assertTrue(vres["diffusion_applied"])
                self.assertTrue(Path(vres["video_path"]).is_file())


if __name__ == "__main__":
    unittest.main()
