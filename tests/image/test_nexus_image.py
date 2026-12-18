"""Tests for standalone nexus_image pluggable extension integrated with nexus_simple."""
from __future__ import annotations

import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from nexus_image import (
    ContourCritic,
    HookPoint,
    MediaProExtension,
    RigLibrary,
    attach_nexus_image,
    mat4_trs_euler,
    sdf_primitive_2d_np,
    solve_rig_hierarchy,
)
from nexus_simple import NexusMemory
from nexus_simple.local_llm import LocalLLMClient, LocalLLMReply
from nexus_simple.media.math_core import TensorCanvas


class NexusExtTests(unittest.TestCase):
    def test_extension_registration_lifecycle_hooks_and_tools(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            hook_trace: list[str] = []
            with NexusMemory(save_dir=tmp, embed_provider="hash_offline", use_bpcn=False) as mem:
                ext = attach_nexus_image(mem)
                ext.hooks.register(HookPoint.BEFORE_PLAN, lambda c: hook_trace.append("before_plan"))
                ext.hooks.register(HookPoint.AFTER_RENDER, lambda c: hook_trace.append("after_render"))

                self.assertEqual([e["name"] for e in mem.list_extensions()], ["nexus_image"])
                self.assertIs(mem.get_extension("nexus_image"), ext)
                self.assertIn("nexus_image", mem.stats()["extensions"])

                tools = mem.extension_tools()
                self.assertTrue({t.name for t in tools}.issuperset({"media_pro_image", "media_pro_video", "media_pro_rigs"}))

                # Tool invocation through NexusMemory.ask_with_tools()
                replies = [
                    LocalLLMReply(json.dumps({"tool": "media_pro_rigs", "arguments": {}}), 10, 10, 1.0),
                    LocalLLMReply("Available rigs listed.", 15, 10, 1.0),
                ]
                with patch.object(LocalLLMClient, "chat", side_effect=lambda *a, **k: replies.pop(0)):
                    ans = mem.ask_with_tools("Which 3D rigs exist?", tools=tools)
                self.assertEqual(len(ans["tool_calls"]), 1)

                res = ext.generate_image(prompt="cute white cat with blue eyes", output_dir=Path(tmp) / "out", stem="cat_ext", width=160, height=160, use_llm=False)
                self.assertTrue(Path(res["image_path"]).is_file())
                self.assertEqual(hook_trace, ["before_plan", "after_render"])
                self.assertTrue(mem.unregister_extension("nexus_image"))
                self.assertIsNone(mem.get_extension("nexus_image"))

    def test_mat4_hierarchy_perspective_z_sort_and_bezier_sdf(self):
        m = mat4_trs_euler(tx=10, ty=-5, rz_deg=90, pivot=(0, 0, 0))
        self.assertAlmostEqual(m[0][3], 10.0, places=5)

        layers = [
            # Put eye FIRST in list with higher z, and head SECOND with lower z -> must sort head before eye!
            {"id": "eye", "parent": "head", "op": "circle", "cx": 50, "cy": 40, "r": 4, "z": 30, "fill": "#10b981"},
            {"id": "head", "op": "circle", "cx": 50, "cy": 50, "r": 20, "z": 15, "transform": {"rotate_deg": 90}, "fill": "#f59e0b"},
            {"id": "smile", "op": "bezier", "p0": [40, 60], "p1": [45, 65], "p2": [55, 65], "p3": [60, 60], "width": 3, "z": 31, "color": "#000000"},
        ]
        solved, _ = solve_rig_hierarchy(layers, 100, 100, sort_by_z=True)
        ids = [l["id"] for l in solved]
        self.assertLess(ids.index("head"), ids.index("eye"))
        eye_item = next(l for l in solved if l["id"] == "eye")
        # Child offset (50, 40) rotated +90 deg around head pivot (50, 50) -> (60, 50)!
        self.assertAlmostEqual(eye_item["cx"], 60.0, delta=1.5)
        self.assertAlmostEqual(eye_item["cy"], 50.0, delta=1.5)

        canvas = TensorCanvas(64, 64)
        d, z_map, _, _, _ = sdf_primitive_2d_np(canvas._xx, canvas._yy, solved[-1], 64, 64)
        if d is not None:
            self.assertGreater(float(z_map.max()), 0.0)

    def test_contour_critic_repairs_z_occlusion_and_backdrop_leak(self):
        layers = [
            {"id": "bg", "op": "rounded_rect", "x": 2, "y": 2, "w": 196, "h": 196, "group": "cat", "z": 50, "fill": "#f8fafc"},
            {"id": "eye_l", "op": "circle", "cx": 100, "cy": 90, "r": 6, "z": 10, "fill": "#22c55e"},
            {"id": "head", "op": "circle", "cx": 100, "cy": 100, "r": 45, "z": 25, "fill": "#ea580c"},
        ]
        repaired, report = ContourCritic().analyze_and_repair(layers, 200, 200)
        self.assertGreaterEqual(report.repaired_count, 2)
        bg = next(l for l in repaired if l["id"] == "bg")
        head = next(l for l in repaired if l["id"] == "head")
        eye = next(l for l in repaired if l["id"] == "eye_l")
        self.assertNotIn("group", bg)
        self.assertGreater(eye["z"], head["z"])
        self.assertLess(repaired.index(head), repaired.index(eye))

    def test_memory_rig_bridge_recall_and_video_audio_sync(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            out_dir = Path(tmp) / "pro_out"
            with NexusMemory(save_dir=tmp, embed_provider="hash_offline", use_bpcn=False) as mem:
                ext = attach_nexus_image(mem)
                # Turn 1: render fox rig via LLM delta reply and save into FactStore + Hot/Cold memory
                llm_delta = json.dumps({"rig": "fox_sitting", "params": {"coat_color": "#e05a1b", "eye_color": "#eab308", "head_tilt_deg": -6}})
                with patch.object(LocalLLMClient, "chat", return_value=LocalLLMReply(llm_delta, 20, 20, 1.0)):
                    r1 = ext.generate_image("Sitting amber fox", output_dir=out_dir, stem="fox_1", width=160, height=160)
                self.assertEqual(r1["rig"], "fox_sitting")
                self.assertTrue(Path(r1["depth_map_path"]).is_file())
                png1 = Path(r1["image_path"]).read_bytes()
                self.assertEqual(struct.unpack(">II", png1[16:24]), (160, 160))

                # Turn 2: follow-up WITHOUT specifying species again -> bridge recalls fox_sitting + coat_color & adds collar!
                r2 = ext.generate_image("Now add a blue collar and tilt head slightly", output_dir=out_dir, stem="fox_2", width=160, height=160, use_llm=False)
                self.assertEqual(r2["rig"], "fox_sitting")
                self.assertTrue(any(e["id"] == "collar_band" for e in r2["contour_dataset"]["elements"]))

                # Turn 3: audio-synced skeletal animation
                snd = mem.generate_sound(
                    spec={"sample_rate": 8000, "duration_s": 0.4, "events": [{"op": "drum_kick", "start_s": 0.0, "duration_s": 0.18, "gain": 0.8}]},
                    output_dir=out_dir,
                    stem="beat",
                )
                vres = ext.generate_video(
                    "Animated fox",
                    output_dir=out_dir,
                    stem="fox_vid",
                    width=128,
                    height=128,
                    fps=8,
                    duration_s=0.4,
                    audio_contour=snd["contour_dataset"],
                )
                self.assertTrue(vres["audio_synced"])
                vbytes = Path(vres["video_path"]).read_bytes()
                self.assertIn(b"acTL", vbytes)

            # CLI verification
            proc = subprocess.run(
                [sys.executable, "-m", "nexus_image", "rigs"],
                cwd=str(Path(__file__).resolve().parents[1]),
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            rigs_json = json.loads(proc.stdout)
            self.assertTrue(any(r["rig"] == "cat_sitting" for r in rigs_json))

    def test_photoreal_fur_flow_iris_tapered_bezier_and_optics(self):
        # Verify backward-compatible math3d facade & red fox coat trait extraction
        from nexus_image import math3d as compat_math3d
        from nexus_image.rigs import _extract_param_hints_from_text

        self.assertIs(compat_math3d.solve_rig_hierarchy, solve_rig_hierarchy)
        fox_traits = _extract_param_hints_from_text("Studio portrait of a red fox with emerald eyes")
        self.assertEqual(fox_traits["coat_color"], "#d97326")
        self.assertEqual(fox_traits["eye_color"], "#2fa36b")

        # Verify tapered bezier SDF is strictly thicker near start p0 than end p3
        canvas = TensorCanvas(64, 64)
        layer = {
            "id": "tail",
            "op": "bezier",
            "p0": [10, 32],
            "p1": [25, 32],
            "p2": [40, 32],
            "p3": [54, 32],
            "width": 16.0,
            "width_end": 2.0,
            "fill": "#d97326",
        }
        d, _, _, _, _ = sdf_primitive_2d_np(canvas._xx, canvas._yy, layer, 64, 64)
        if d is not None:
            # At y=32-6=26 near x=10, point is inside root (d < 0); near x=54 it is outside tip (d > 0)
            self.assertLess(float(d[26, 12]), 0.0)
            self.assertGreater(float(d[26, 52]), 0.0)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            out_dir = Path(tmp) / "photo_out"
            with NexusMemory(save_dir=tmp, embed_provider="hash_offline", use_bpcn=False) as mem:
                ext = attach_nexus_image(mem)
                for rid, stem in (("cat_sitting", "cat_p"), ("robot_mascot", "bot_p"), ("tree_oak", "oak_p")):
                    res = ext.generate_image(
                        spec=RigLibrary.instantiate(rid, width=160, height=160),
                        output_dir=out_dir,
                        stem=stem,
                        width=160,
                        height=160,
                        render_quality="photo",
                        remember=False,
                    )
                    self.assertEqual(res["render_quality"], "photo")
                    self.assertTrue(Path(res["image_path"]).is_file())

    def test_open_ai_composer_csg_lathe_blob_and_environments(self):
        from nexus_image import expand_ai_scene_spec

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            out_dir = Path(tmp) / "ai_out"
            with NexusMemory(save_dir=tmp, embed_provider="hash_offline", use_bpcn=False) as mem:
                ext = attach_nexus_image(mem)
                # 1. Open-vocabulary still-life prompt resolved into Lathe ceramic mug + CSG handle + steam blobs + dark_luxury env
                r_mug = ext.generate_image(
                    prompt="Steaming ceramic coffee mug in dark studio",
                    output_dir=out_dir,
                    stem="ai_mug",
                    width=192,
                    height=192,
                    use_llm=False,
                    remember=False,
                )
                self.assertEqual(r_mug["planner"], "prefab_scene_composer")
                self.assertEqual(r_mug["environment"], "dark_luxury")
                self.assertTrue(Path(r_mug["image_path"]).is_file())
                self.assertTrue(Path(r_mug["depth_map_path"]).is_file())

                # 2. Custom open AI blueprint with sunset env, house, lake, pine trees, crescent moon & emissive glow
                spec = expand_ai_scene_spec({
                    "environment": "sunset",
                    "prefabs": [
                        {"type": "pine_tree", "x": 0.18, "y": 0.56},
                        {"type": "house_cottage", "x": 0.52, "y": 0.58},
                        {"type": "pond_water", "x": 0.52, "y": 0.82},
                        {"type": "moon_crescent", "x": 0.22, "y": 0.18},
                    ],
                }, width=192, height=192)
                r_scene = ext.generate_image(spec=spec, output_dir=out_dir, stem="ai_cottage", width=192, height=192, remember=False)
                self.assertEqual(r_scene["environment"], "sunset")
                self.assertGreaterEqual(r_scene["ops_executed"], 10)
                self.assertTrue(Path(r_scene["image_path"]).is_file())

    def test_cascaded_ddim_diffusion_and_trajectory(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            out_dir = Path(tmp) / "ddim_out"
            with NexusMemory(save_dir=tmp, embed_provider="hash_offline", use_bpcn=False) as mem:
                ext = attach_nexus_image(mem)
                res = ext.generate_image(
                    prompt="Glowing crystal prism over a dark night lake under crescent moon and clouds",
                    output_dir=out_dir,
                    stem="crystal_gen",
                    width=192,
                    height=192,
                    render_quality="generative",
                    diffusion_steps=10,
                    cfg_scale=4.5,
                    save_trajectory=True,
                    use_llm=False,
                    remember=False,
                )
                self.assertEqual(res["render_quality"], "generative")
                self.assertIn(res["diffusion"]["sampler"], ("cascaded_ddim", "cascaded_heun"))
                self.assertGreaterEqual(res["diffusion"]["steps_executed"], 8)
                self.assertEqual(len(res["diffusion"]["trajectory_paths"]), 2)
                for tp in res["diffusion"]["trajectory_paths"]:
                    self.assertTrue(Path(tp).is_file())
                self.assertTrue(Path(res["image_path"]).is_file())

    def test_new_3d_primitives_spectral_prior_owl_critic_and_open_video(self):
        from nexus_image import (
            SpectralTexturePrior,
            apply_aerial_depth_haze,
            apply_chromatic_aberration,
            detect_environment_from_prompt,
            detect_prefabs_from_prompt,
        )
        import numpy as np

        canvas = TensorCanvas(64, 64)
        for op_layer in (
            {"id": "se", "op": "superellipse", "cx": 32, "cy": 32, "rx": 18, "ry": 14, "exp": 3.5, "fill": "#38bdf8"},
            {"id": "tr", "op": "torus", "cx": 32, "cy": 32, "major_r": 20, "minor_r": 6, "tilt_aspect": 0.4, "fill": "#fde047"},
            {"id": "cn", "op": "cone", "cx": 32, "cy": 32, "top_r": 2, "bot_r": 16, "h": 36, "fill": "#16a34a"},
            {"id": "ar", "op": "arch", "cx": 32, "cy": 36, "rx": 16, "h": 40, "hollow": True, "fill": "#94a3b8"},
        ):
            d, z_map, _, _, _ = sdf_primitive_2d_np(canvas._xx, canvas._yy, op_layer, 64, 64)
            self.assertIsNotNone(d)
            self.assertGreater(float(z_map.max()), 0.0)
            self.assertLess(float(d.min()), 0.0)
            self.assertGreater(float(d.max()), 0.0)

        # Optical passes check
        rgb = np.full((64, 64, 3), 0.5, dtype=np.float32)
        depth = np.linspace(0.05, 0.95, 64, dtype=np.float32)[:, None] * np.ones((1, 64), dtype=np.float32)
        hazed = apply_aerial_depth_haze(rgb, depth, haze_color="#9ab4d6", strength=0.35)
        self.assertGreater(float(hazed[2, 32, 2]), float(rgb[2, 32, 2]))
        aberrated = apply_chromatic_aberration(hazed, strength=0.004)
        self.assertEqual(aberrated.shape, (64, 64, 3))

        # Critic Celestial Safe Zone Guard lifts low overlapping moon into upper sky
        low_moon = [
            {"id": "sky", "op": "rect", "x": 0, "y": 0, "w": 200, "h": 200, "z": 0, "fill": "#0f172a"},
            {"id": "moon", "op": "crescent", "cx": 100, "cy": 140, "r": 18, "z": 5, "fill": "#fef08a"},
        ]
        repaired, report = ContourCritic().analyze_and_repair(low_moon, 200, 200)
        moon_repaired = next(l for l in repaired if l["id"] == "moon")
        self.assertLess(moon_repaired["cy"], 60.0)
        self.assertTrue(any(iss.kind == "celestial_overlap" for iss in report.issues))

        # Owl rig + City/Aurora/Galaxy prompt detection & SpectralTexturePrior NexusMemory persistence
        self.assertEqual(RigLibrary.detect_rig_from_prompt("Perched snowy owl in pine winter forest"), "owl_perched")
        self.assertEqual(detect_environment_from_prompt("Cyberpunk neon city skyline reflection at night"), "cyber_city")
        self.assertEqual(detect_environment_from_prompt("Spiral galaxy nebula planet in deep cosmos"), "cosmos")
        self.assertTrue(any(p["type"] == "aurora_ribbon" for p in detect_prefabs_from_prompt("Northern lights aurora over pine lake")))
        self.assertTrue(any(p["type"] == "flower_garden" for p in detect_prefabs_from_prompt("Glowing summer flower garden")))

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            out_dir = Path(tmp) / "upgrade_out"
            with NexusMemory(save_dir=tmp, embed_provider="hash_offline", use_bpcn=False) as mem:
                ext = attach_nexus_image(mem)
                res_owl = ext.generate_image(
                    prompt="Barn owl perched on winter pine branch at night",
                    output_dir=out_dir,
                    stem="owl_heun",
                    width=160,
                    height=160,
                    render_quality="generative",
                    diffusion_sampler="heun",
                    diffusion_steps=8,
                    use_llm=False,
                )
                self.assertEqual(res_owl["rig"], "owl_perched")
                self.assertEqual(res_owl["diffusion"]["sampler"], "cascaded_heun")
                self.assertEqual(res_owl["diffusion"]["spectral_prior"], "feather")
                recalled_prior = SpectralTexturePrior.load_from_memory(mem, "feather")
                self.assertEqual(recalled_prior.kind, "feather")
                syn = recalled_prior.synthesize(64, 64, seed=7)
                self.assertEqual(syn.shape, (64, 64, 3))

                # Open-scene video auto-motion without hero rig (glowing floating crystal)
                vid = ext.generate_video(
                    prompt="Floating glowing crystal over dark night water",
                    output_dir=out_dir,
                    stem="crystal_loop",
                    width=112,
                    height=112,
                    fps=6,
                    duration_s=0.5,
                    use_llm=False,
                )
                vbytes = Path(vid["video_path"]).read_bytes()
                self.assertIn(b"acTL", vbytes)
                self.assertGreaterEqual(vid["frame_count"], 3)

    def test_loadable_pytorch_and_rnc_micro_experts_and_three_phase_pipeline(self):
        import numpy as np
        import torch
        from nexus_simple.runtimes.weight_compression import compress_weights

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            # 1. Simulate external standard PyTorch CNN checkpoint (generic feature extractor shape)
            ext_pt = root / "ext_fur.pt"
            external_state = {
                "stem.conv.weight": torch.randn(24, 3, 5, 5) * 0.05,
                "stem.conv.bias": torch.zeros(24),
                "head.conv.weight": torch.randn(3, 24, 3, 3) * 0.05,
                "head.conv.bias": torch.zeros(3),
            }
            torch.save(external_state, str(ext_pt))

            # 2. Simulate RNC-compressed weight matrix extracted from an external model for sky region
            sky_npz = root / "ext_sky_raw.npz"
            sky_rnc = root / "ext_sky.rnc"
            np.savez(
                str(sky_npz),
                conv1=np.random.default_rng(7).normal(0.0, 0.04, size=(16, 7, 3, 3)).astype(np.float32).reshape(16, 63),
            )
            compress_weights(sky_npz, sky_rnc, rows=16)

            with NexusMemory(save_dir=tmp, embed_provider="hash_offline", use_bpcn=False) as mem:
                ext = attach_nexus_image(mem)
                ext.register_region_expert("plumage_fur", ext_pt, strength=0.70)
                ext.register_region_expert("sky", sky_rnc, strength=0.60)

                res = ext.generate_image(
                    prompt="Perched barn owl in night pine forest",
                    output_dir=root / "phases_out",
                    stem="owl_3phase",
                    width=160,
                    height=160,
                    render_quality="generative",
                    style="cinematic_oil",
                    diffusion_steps=8,
                    save_phases=True,
                    use_llm=False,
                )
                diff = res["diffusion"]
                self.assertEqual(diff["style"], "cinematic_oil")
                self.assertTrue(Path(diff["phase_paths"]["phase1_silhouette"]).is_file())
                self.assertTrue(Path(diff["phase_paths"]["phase2_shadows"]).is_file())
                loaded_map = {e["region"]: e["source"] for e in diff["micro_experts"]}
                self.assertEqual(loaded_map.get("plumage_fur"), "file:ext_fur.pt")
                self.assertEqual(loaded_map.get("sky"), "file:ext_sky.rnc")
                # Scene has no water -> water micro-expert must NOT be lazy-loaded!
                self.assertNotIn("water", loaded_map)

                # 3. Verify 2D Linear matrix projection + real PyTorch pair distillation inside a ROI mask
                from nexus_image import MicroRegionExpert, project_external_state_dict

                proj_lin = project_external_state_dict({"fc1.weight": torch.randn(16, 7) * 0.1, "fc2.weight": torch.randn(3, 16) * 0.1})
                self.assertEqual(tuple(proj_lin["conv1.weight"].shape), (16, 7, 3, 3))

                water_exp = MicroRegionExpert(region="water", strength=0.8)
                src_patch = np.full((32, 32, 3), 0.35, dtype=np.float32)
                tgt_patch = np.clip(src_patch + np.array([0.04, 0.08, 0.12], dtype=np.float32), 0.0, 1.0)
                roi = np.zeros((32, 32), dtype=np.float32)
                roi[8:24, 8:24] = 1.0
                distill_stats = water_exp.distill_from_pair(src_patch, tgt_patch, region_mask=roi, steps=18, lr=0.04)
                self.assertLess(distill_stats["final_mse"], distill_stats["initial_mse"] * 0.6)

            # CLI verification for new `experts` & `styles` subcommands
            for subcmd in ("experts", "styles"):
                proc = subprocess.run(
                    [sys.executable, "-m", "nexus_image", subcmd],
                    cwd=str(Path(__file__).resolve().parents[1]),
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                parsed = json.loads(proc.stdout)
                self.assertTrue(parsed)

    def test_continuity_zero_rerender_edit_extend_series_and_external_addon(self):
        import numpy as np
        from nexus_image import attach_nexus_image, load_anchor_from_memory, load_rgb_image

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            with NexusMemory(save_dir=tmp, embed_provider="hash_offline", use_bpcn=False) as mem:
                img = attach_nexus_image(mem)
                base = img.generate_image(
                    prompt="Sitting ginger cat in studio",
                    output_dir=root / "cont",
                    stem="cat_base",
                    width=160,
                    height=160,
                    style="cinematic_oil",
                    use_llm=False,
                )
                base_arr = load_rgb_image(base["image_path"])
                anc = load_anchor_from_memory(mem, "active")
                self.assertIsNotNone(anc)
                self.assertEqual(anc.rig, "cat_sitting")

                # 1. Partial edit inside bbox: outside pixels MUST stay pixel-identical (0 rerender!)
                edited = img.edit_region(
                    anchor_id="active",
                    prompt="glowing lantern",
                    bbox=(0.05, 0.35, 0.32, 0.72),
                    output_dir=root / "cont",
                    stem="cat_edit",
                )
                edit_arr = load_rgb_image(edited["image_path"])
                # Untouched right half (x >= 60) must be literally identical byte-for-byte!
                self.assertAlmostEqual(float(np.max(np.abs(edit_arr[:, 60:] - base_arr[:, 60:]))), 0.0, places=5)
                # Inside bbox (x: 10..48, y: 58..112) must actually change
                self.assertGreater(float(np.mean(np.abs(edit_arr[58:112, 10:48] - base_arr[58:112, 10:48]))), 0.01)

                # 2. Outpaint / extend right by 50%: left 160x160 stays identical!
                extended = img.extend_canvas(
                    edited["image_path"],
                    direction="right",
                    expand_ratio=0.5,
                    prompt="pine tree",
                    output_dir=root / "cont",
                    stem="cat_pan",
                )
                self.assertEqual(extended["new_size"], (240, 160))
                ext_arr = load_rgb_image(extended["image_path"])
                self.assertEqual(ext_arr.shape, (160, 240, 3))
                self.assertAlmostEqual(float(np.max(np.abs(ext_arr[:, :160] - edit_arr))), 0.0, places=5)
                self.assertGreater(float(np.std(ext_arr[:, 168:])), 0.01)

                # 3. Consistent character series: preserve rig/identity across new environment
                seq = img.continue_series(
                    prompt="Add tilted head to sunset",
                    anchor_id="active",
                    environment="sunset",
                    output_dir=root / "cont",
                    stem="cat_series2",
                )
                self.assertEqual(seq["rig"], "cat_sitting")
                self.assertEqual(seq["environment"], "sunset")

                # 4. External model addon: refine synthetic external image without full rerender
                ext_synth = np.zeros((96, 96, 3), dtype=np.float32)
                ext_synth[:48, :, 2] = 0.45  # smooth sky top
                ext_synth[48:, :, 2] = 0.65  # blue water bottom
                ext_synth[36:60, 36:60] = np.array([0.85, 0.35, 0.2], dtype=np.float32)  # center warm rock
                addon = img.refine_external_image(
                    ext_synth,
                    target_regions=["water", "sky"],
                    style="cyber_neon",
                    output_dir=root / "cont",
                    stem="addon_out",
                )
                self.assertTrue(Path(addon["image_path"]).is_file())
                self.assertTrue(set(addon["target_regions"]).issubset({"water", "sky"}))


if __name__ == "__main__":
    unittest.main()
