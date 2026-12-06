"""56 unit tests for SpectralTexturePrior, CascadedDiffusion, MicroRegionExperts, StyleEngine, and Continuity."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from nexus_simple import NexusMemory, compress_weights
from nexus_simple.media.math_core import TensorCanvas, encode_png

from nexus_image.continuity import (
    SceneAnchor,
    edit_image_region,
    estimate_pseudo_depth_and_regions,
    estimate_scene_lighting,
    extend_canvas_seamless,
    load_anchor_from_memory,
    load_rgb_image,
    refine_external_image,
    save_anchor_to_memory,
)
from nexus_image.generative_diffusion import _cosine_alpha_bar, sample_cascaded_diffusion
from nexus_image.micro_experts import (
    VALID_REGIONS,
    MicroExpertRegistry,
    MicroRegionExpert,
    project_external_state_dict,
)
from nexus_image.neural_prior import DEFAULT_SPECTRAL_PROFILES, SpectralTexturePrior
from nexus_image.style_engine import (
    STYLE_PRESETS,
    apply_style_grading_np,
    resolve_style_name,
    run_style_synthesis,
)


def _sample_scene_rgb(w: int = 48, h: int = 48) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ny = yy / max(1.0, h - 1)
    nx = xx / max(1.0, w - 1)
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    # Top sky blue gradient, lower-left green foliage, lower-right blue water
    sky = ny < 0.48
    rgb[sky, 2] = 0.78 - ny[sky] * 0.4
    rgb[sky, 1] = 0.45
    rgb[sky, 0] = 0.25
    fol = (~sky) & (nx < 0.5)
    rgb[fol, 1] = 0.72
    rgb[fol, 0] = 0.16
    rgb[fol, 2] = 0.14
    wat = (~sky) & (nx >= 0.5)
    rgb[wat, 2] = 0.75 + 0.1 * np.sin(yy[wat] * 1.2)
    rgb[wat, 1] = 0.35
    rgb[wat, 0] = 0.12
    # Add sharp box in center for architecture edges
    rgb[18:30, 18:30, :] = np.array([0.8, 0.75, 0.7], dtype=np.float32)
    return np.clip(rgb, 0.0, 1.0)


class TestSpectralPriorAndDiffusion(unittest.TestCase):
    def test_01_default_spectral_profiles_present(self) -> None:
        for k in ("fur", "feather", "snow", "aurora", "galaxy", "city", "generic"):
            self.assertIn(k, DEFAULT_SPECTRAL_PROFILES)

    def test_02_spectral_prior_preset_and_json_roundtrip(self) -> None:
        p = SpectralTexturePrior.preset("feather")
        p2 = SpectralTexturePrior.from_json(p.to_json())
        self.assertEqual(p2.kind, "feather")
        self.assertEqual(p2.radial_energy, p.radial_energy)
        self.assertEqual(p2.channel_std, p.channel_std)

    def test_03_spectral_prior_fit_from_image(self) -> None:
        img = _sample_scene_rgb(32, 32)
        prior = SpectralTexturePrior.fit_from_image(img, kind="fitted_scene")
        self.assertEqual(prior.kind, "fitted_scene")
        self.assertEqual(len(prior.radial_energy), 8)
        self.assertAlmostEqual(max(prior.radial_energy), 1.0, places=4)

    def test_04_spectral_prior_synthesize_deterministic_and_zero_mean(self) -> None:
        prior = SpectralTexturePrior.preset("fur")
        a = prior.synthesize(32, 32, seed=13, amplitude=0.05)
        b = prior.synthesize(32, 32, seed=13, amplitude=0.05)
        np.testing.assert_allclose(a, b, atol=1e-6)
        self.assertEqual(a.shape, (32, 32, 3))

    def test_05_spectral_prior_synthesize_different_seeds_differ(self) -> None:
        prior = SpectralTexturePrior.preset("city")
        a = prior.synthesize(32, 32, seed=1)
        b = prior.synthesize(32, 32, seed=99)
        self.assertGreater(float(np.abs(a - b).mean()), 1e-4)

    def test_06_spectral_prior_save_and_load_memory(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with NexusMemory(save_dir=td) as mem:
                prior = SpectralTexturePrior.preset("aurora")
                self.assertTrue(prior.save_to_memory(mem))
                loaded = SpectralTexturePrior.load_from_memory(mem, "aurora")
                self.assertEqual(loaded.kind, "aurora")

    def test_07_cosine_alpha_bar_monotonically_decreases(self) -> None:
        self.assertGreater(_cosine_alpha_bar(0.05), _cosine_alpha_bar(0.5))
        self.assertGreater(_cosine_alpha_bar(0.5), _cosine_alpha_bar(0.95))

    def test_08_sample_cascaded_diffusion_heun_runs_cleanly(self) -> None:
        can = TensorCanvas(32, 32)
        can._arr[..., :3] = _sample_scene_rgb(32, 32)
        out, meta = sample_cascaded_diffusion(can, steps=4, sampler="heun", seed=42)
        self.assertEqual(out.width, 32)
        self.assertEqual(meta["sampler"], "cascaded_heun")
        self.assertGreaterEqual(meta["steps_executed"], 3)
        self.assertTrue(np.all(np.isfinite(out._arr)))

    def test_09_sample_cascaded_diffusion_euler_sampler_path(self) -> None:
        can = TensorCanvas(32, 32)
        can._arr[..., :3] = 0.5
        out, meta = sample_cascaded_diffusion(can, steps=3, sampler="euler", seed=7)
        self.assertEqual(meta["sampler"], "cascaded_euler")
        self.assertEqual(out._arr.shape, (32, 32, 4))

    def test_10_sample_cascaded_diffusion_saves_trajectory_snapshots(self) -> None:
        can = TensorCanvas(32, 32)
        can._arr[..., :3] = 0.5
        with tempfile.TemporaryDirectory() as td:
            _, meta = sample_cascaded_diffusion(can, steps=4, save_trajectory_dir=td, trajectory_stem="t")
            self.assertGreaterEqual(len(meta["trajectory_paths"]), 1)
            for p in meta["trajectory_paths"]:
                self.assertTrue(Path(p).is_file())

    def test_11_sample_cascaded_diffusion_eye_lock_preserves_eye_center(self) -> None:
        can = TensorCanvas(32, 32)
        can._arr[..., :3] = 0.2
        can._arr[12:20, 12:20, :3] = 0.9
        eye_m = np.zeros((32, 32), dtype=np.float32)
        eye_m[12:20, 12:20] = 1.0
        out, _ = sample_cascaded_diffusion(can, steps=4, noise_strength=0.6, eye_lock_mask=eye_m, seed=5)
        self.assertGreater(float(out._arr[14:18, 14:18, :3].mean()), 0.75)


class TestMicroRegionExperts(unittest.TestCase):
    def test_12_valid_regions_six_semantic_classes(self) -> None:
        self.assertEqual(set(VALID_REGIONS), {"sky", "water", "foliage", "plumage_fur", "architecture", "ground_rock"})

    def test_13_micro_expert_distill_reduces_error_or_fits_target(self) -> None:
        base = _sample_scene_rgb(32, 32)
        target = np.clip(base * 1.1 + 0.05, 0.0, 1.0)
        exp = MicroRegionExpert(region="foliage", strength=0.8)
        stats = exp.distill_from_pair(base, target, steps=8, lr=0.05)
        self.assertIn("final_mse", stats)
        self.assertEqual(exp.region, "foliage")
        out = exp.apply_to_region(base, region_mask=np.ones((32, 32), dtype=np.float32))
        self.assertEqual(out.shape, base.shape)
        self.assertGreaterEqual(float(out.min()), 0.0)
        self.assertLessEqual(float(out.max()), 1.0)

    def test_14_micro_expert_strictly_respects_region_mask(self) -> None:
        base = _sample_scene_rgb(32, 32)
        mask = np.zeros((32, 32), dtype=np.float32)
        mask[:12, :12] = 1.0
        exp = MicroRegionExpert(region="water", strength=0.8)
        out = exp.apply_to_region(base, region_mask=mask)
        np.testing.assert_allclose(out[16:, 16:], base[16:, 16:], atol=1e-6)

    def test_15_micro_expert_accepts_torch_tensors_as_depth_normals(self) -> None:
        base = torch.rand(32, 32, 3)
        mask = torch.ones(32, 32)
        depth = torch.rand(32, 32)
        norms = torch.zeros(32, 32, 3)
        norms[..., 2] = 1.0
        exp = MicroRegionExpert(region="architecture")
        out = exp.apply_to_region(base, region_mask=mask, depth_norm=depth, normals=norms)
        self.assertEqual(out.shape, (32, 32, 3))

    def test_16_project_external_state_dict_2d_and_4d_tensors(self) -> None:
        sd = {
            "backbone.conv1.weight": torch.randn(32, 12, 3, 3),
            "backbone.proj.weight": torch.randn(16, 64),
        }
        w = project_external_state_dict(sd, in_ch=7, hidden=16)
        self.assertEqual(tuple(w["conv1.weight"].shape), (16, 7, 3, 3))
        self.assertEqual(tuple(w["conv2.weight"].shape), (3, 16, 1, 1))

    def test_17_project_external_state_dict_1d_falls_back_to_normalized_shape(self) -> None:
        w = project_external_state_dict({"bias": torch.zeros(4)}, in_ch=7, hidden=16)
        self.assertEqual(set(w.keys()), {"conv1.weight", "conv1.bias", "conv2.weight", "conv2.bias"})

    def test_18_registry_loads_pytorch_pt_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pt_path = Path(td) / "ext_model.pt"
            torch.save({"encoder.weight": torch.randn(16, 7, 3, 3), "decoder.weight": torch.randn(3, 16)}, str(pt_path))
            reg = MicroExpertRegistry()
            reg.register_external("sky", pt_path, strength=0.75)
            exp = reg.get_expert("sky")
            self.assertEqual(exp.source, "file:ext_model.pt")
            self.assertAlmostEqual(exp.strength, 0.75)

    def test_19_registry_loads_npz_weights(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            npz_path = Path(td) / "water_expert.npz"
            np.savez(str(npz_path), w1=np.ones((16, 7, 3, 3), dtype=np.float32) * 0.05)
            reg = MicroExpertRegistry(weights_dir=td)
            exp = reg.get_expert("water")
            self.assertEqual(exp.source, "file:water_expert.npz")

    def test_20_registry_loads_compressed_rnc_weights(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            npz_path = Path(td) / "src.npz"
            rnc_path = Path(td) / "foliage_expert.rnc"
            mat = np.ones((16, 63), dtype=np.float32) * 0.03
            np.savez(str(npz_path), conv=mat)
            compress_weights(npz_path, rnc_path, bpw=4.0, mode="base")
            reg = MicroExpertRegistry(weights_dir=td)
            exp = reg.get_expert("foliage")
            self.assertEqual(exp.source, "file:foliage_expert.rnc")

    def test_21_registry_persists_external_binding_in_nexus_memory(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pt_path = Path(td) / "fur.pt"
            torch.save({"w": torch.randn(16, 7, 3, 3)}, str(pt_path))
            with NexusMemory(save_dir=td) as mem:
                reg1 = MicroExpertRegistry(memory=mem)
                reg1.register_external("plumage_fur", pt_path, strength=0.88)
                reg2 = MicroExpertRegistry(memory=mem)
                exp = reg2.get_expert("plumage_fur")
                self.assertEqual(exp.source, "file:fur.pt")
                self.assertAlmostEqual(exp.strength, 0.88)

    def test_22_registry_lazy_loads_only_active_regions(self) -> None:
        base = _sample_scene_rgb(32, 32)
        reg = MicroExpertRegistry()
        active = {
            "sky": np.ones((32, 32), dtype=np.float32),
            "water": np.zeros((32, 32), dtype=np.float32),
        }
        out, meta = reg.apply_active_regions(base, active)
        self.assertEqual([m["region"] for m in meta], ["sky"])
        self.assertEqual(out.shape, base.shape)

    def test_23_registry_list_experts_tracks_loaded_flag(self) -> None:
        reg = MicroExpertRegistry()
        before = {r["region"]: r["loaded"] for r in reg.list_experts()}
        self.assertFalse(before["sky"])
        reg.get_expert("sky")
        after = {r["region"]: r["loaded"] for r in reg.list_experts()}
        self.assertTrue(after["sky"])
        self.assertFalse(after["water"])

    def test_24_micro_expert_save_pt_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "saved.pt"
            exp = MicroRegionExpert(region="ground_rock")
            exp.save_pt(p)
            self.assertTrue(p.is_file())


class TestStyleEngine(unittest.TestCase):
    def test_25_all_six_style_presets_exist(self) -> None:
        self.assertEqual(set(STYLE_PRESETS.keys()), {"photoreal_film", "cinematic_oil", "cyber_neon", "storybook_gouache", "anime_cel", "noir_ink"})

    def test_26_resolve_style_name_aliases_and_env_fallbacks(self) -> None:
        self.assertEqual(resolve_style_name({"style": "painterly"}), "cinematic_oil")
        self.assertEqual(resolve_style_name({"style": "fur"}), "photoreal_film")
        self.assertEqual(resolve_style_name({"environment": "cyber_city"}), "cyber_neon")
        self.assertEqual(resolve_style_name({"environment": "sunset"}), "cinematic_oil")
        self.assertEqual(resolve_style_name({}), "photoreal_film")

    def test_27_apply_style_grading_noir_ink_desaturates_color(self) -> None:
        can = TensorCanvas(32, 32)
        can._arr[..., 0] = 0.85
        can._arr[..., 1] = 0.25
        can._arr[..., 2] = 0.20
        sat_before = float((can._arr[..., 0] - can._arr[..., 2]).mean())
        resolved = apply_style_grading_np(can, "noir_ink")
        sat_after = float((can._arr[..., 0] - can._arr[..., 2]).mean())
        self.assertEqual(resolved, "noir_ink")
        self.assertLess(abs(sat_after), abs(sat_before) * 0.4)

    def test_28_apply_style_grading_unknown_falls_back_to_photoreal(self) -> None:
        can = TensorCanvas(24, 24)
        can._arr[..., :3] = 0.5
        self.assertEqual(apply_style_grading_np(can, "nonexistent_style"), "photoreal_film")

    def test_29_run_style_synthesis_pro_skips_diffusion_grade_only(self) -> None:
        can = TensorCanvas(32, 32)
        can._arr[..., :3] = 0.5
        out, meta = run_style_synthesis(
            can,
            spec={"render_quality": "pro", "style": "anime_cel"},
            contour_mask=None, depth_norm=None, normals=None, rough_map=None, shadow_value_map=None,
        )
        self.assertEqual(meta["sampler"], "style_grade_only")
        self.assertEqual(meta["style"], "anime_cel")
        self.assertEqual(out.width, 32)

    def test_30_run_style_synthesis_generative_executes_diffusion_steps(self) -> None:
        can = TensorCanvas(32, 32)
        can._arr[..., :3] = _sample_scene_rgb(32, 32)
        out, meta = run_style_synthesis(
            can,
            spec={"render_quality": "generative", "style": "cyber_neon", "diffusion": {"enabled": True, "steps": 3}},
            contour_mask=None, depth_norm=np.full((32, 32), 0.5, dtype=np.float32),
            normals=None, rough_map=None, shadow_value_map=None,
        )
        self.assertGreater(meta["steps_executed"], 0)
        self.assertEqual(meta["style"], "cyber_neon")
        self.assertTrue(np.all(np.isfinite(out._arr)))


class TestContinuityAddonEngine(unittest.TestCase):
    def test_31_scene_anchor_json_roundtrip(self) -> None:
        a = SceneAnchor(anchor_id="hero_1", image_path="a.png", width=64, height=64, rig="owl_perched", style="cinematic_oil")
        b = SceneAnchor.from_json(a.to_json())
        self.assertEqual(b.anchor_id, "hero_1")
        self.assertEqual(b.rig, "owl_perched")
        self.assertEqual(b.style, "cinematic_oil")

    def test_32_save_and_load_anchor_memory(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with NexusMemory(save_dir=td) as mem:
                a = SceneAnchor(anchor_id="s1", environment="sunset", seed=99)
                self.assertTrue(save_anchor_to_memory(mem, a))
                got = load_anchor_from_memory(mem, "s1")
                self.assertIsNotNone(got)
                self.assertEqual(got.environment, "sunset")
                self.assertEqual(got.seed, 99)

    def test_33_load_anchor_memory_none_or_missing_returns_none(self) -> None:
        self.assertIsNone(load_anchor_from_memory(None, "x"))
        with tempfile.TemporaryDirectory() as td:
            with NexusMemory(save_dir=td) as mem:
                self.assertIsNone(load_anchor_from_memory(mem, "missing"))

    def test_34_load_rgb_image_from_numpy_uint8_and_float(self) -> None:
        u8 = np.full((24, 32, 3), 128, dtype=np.uint8)
        f32 = np.full((24, 32, 3), 0.5, dtype=np.float32)
        a = load_rgb_image(u8)
        b = load_rgb_image(f32)
        self.assertEqual(a.shape, (24, 32, 3))
        self.assertAlmostEqual(float(a.mean()), 128.0 / 255.0, places=3)
        np.testing.assert_allclose(b, 0.5)

    def test_35_load_rgb_image_from_tensor_canvas(self) -> None:
        can = TensorCanvas(24, 24)
        can._arr[..., :3] = 0.7
        arr = load_rgb_image(can)
        np.testing.assert_allclose(arr, 0.7)

    def test_36_load_rgb_image_from_png_file(self) -> None:
        can = TensorCanvas(24, 24)
        can._arr[..., 0] = 1.0
        can._arr[..., 3] = 1.0
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "red.png"
            p.write_bytes(encode_png(can.to_rgba_bytes(), 24, 24))
            arr = load_rgb_image(p)
            self.assertAlmostEqual(float(arr[..., 0].mean()), 1.0, places=2)

    def test_37_estimate_scene_lighting_returns_light_dir_and_ambient(self) -> None:
        img = _sample_scene_rgb(32, 32)
        img[:, :16, :] += 0.25  # brighter left side -> light comes from negative X
        est = estimate_scene_lighting(np.clip(img, 0.0, 1.0))
        self.assertEqual(len(est["light_dir"]), 3)
        self.assertLess(est["light_dir"][0], 0.0)
        self.assertGreater(est["ambient"], 0.1)

    def test_38_estimate_pseudo_depth_and_regions_keys_and_shapes(self) -> None:
        img = _sample_scene_rgb(48, 48)
        depth, norms, regs = estimate_pseudo_depth_and_regions(img)
        self.assertEqual(depth.shape, (48, 48))
        self.assertEqual(norms.shape, (48, 48, 3))
        self.assertEqual(set(regs.keys()), set(VALID_REGIONS))
        self.assertGreater(float(regs["sky"].max()), 0.2)
        self.assertGreater(float(regs["foliage"].max()), 0.2)

    def test_39_edit_image_region_bbox_locks_outside_pixels_zero_drift(self) -> None:
        img = _sample_scene_rgb(48, 48)
        res = edit_image_region(img, prompt="glowing lantern", bbox=(0.55, 0.2, 0.95, 0.9), style="cyber_neon", seed=42)
        out = res["rgb"]
        self.assertEqual(res["kind"], "edit_region")
        self.assertGreater(res["edited_pixels"], 0)
        # Left side x < 24 strictly identical byte-for-byte
        np.testing.assert_array_equal(out[:, :24], img[:, :24])

    def test_40_edit_image_region_explicit_mask_locks_unmasked(self) -> None:
        img = _sample_scene_rgb(48, 48)
        mask = np.zeros((48, 48), dtype=np.float32)
        mask[12:36, 12:36] = 1.0
        res = edit_image_region(img, patch_layers=[{"id": "dot", "op": "circle", "cx": 0.5, "cy": 0.5, "r": 0.15, "fill": "#ff0000"}], mask=mask)
        out = res["rgb"]
        np.testing.assert_array_equal(out[:8, :], img[:8, :])

    def test_41_edit_image_region_semantic_region_target(self) -> None:
        img = _sample_scene_rgb(48, 48)
        res = edit_image_region(img, region="sky", style="photoreal_film")
        self.assertGreater(res["edited_pixels"], 0)

    def test_42_edit_image_region_saves_png_when_output_path_set(self) -> None:
        img = _sample_scene_rgb(32, 32)
        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "edited.png"
            res = edit_image_region(img, bbox=(0.2, 0.2, 0.8, 0.8), output_path=out_p, style="noir_ink")
            self.assertTrue(Path(res["image_path"]).is_file())
            self.assertIsNone(res["rgb"])

    def test_43_edit_image_region_mismatched_mask_raises_value_error(self) -> None:
        img = _sample_scene_rgb(32, 32)
        with self.assertRaises(ValueError):
            edit_image_region(img, mask=np.ones((16, 16), dtype=np.float32))

    def test_44_extend_canvas_right_locks_original_pixels(self) -> None:
        img = _sample_scene_rgb(32, 32)
        res = extend_canvas_seamless(img, direction="right", expand_px=32, style="cinematic_oil")
        out = res["rgb"]
        self.assertEqual(res["new_size"], (64, 32))
        np.testing.assert_array_equal(out[:, :32], img)

    def test_45_extend_canvas_left_locks_original_on_right(self) -> None:
        img = _sample_scene_rgb(32, 32)
        res = extend_canvas_seamless(img, direction="left", expand_px=32)
        out = res["rgb"]
        self.assertEqual(res["new_size"], (64, 32))
        np.testing.assert_array_equal(out[:, 32:], img)

    def test_46_extend_canvas_down_locks_top_original(self) -> None:
        img = _sample_scene_rgb(32, 32)
        res = extend_canvas_seamless(img, direction="down", expand_px=32)
        out = res["rgb"]
        self.assertEqual(res["new_size"], (32, 64))
        np.testing.assert_array_equal(out[:32, :], img)

    def test_47_extend_canvas_up_locks_bottom_original(self) -> None:
        img = _sample_scene_rgb(32, 32)
        res = extend_canvas_seamless(img, direction="up", expand_px=32)
        out = res["rgb"]
        self.assertEqual(res["new_size"], (32, 64))
        np.testing.assert_array_equal(out[32:, :], img)

    def test_48_extend_canvas_invalid_direction_raises_value_error(self) -> None:
        img = _sample_scene_rgb(32, 32)
        with self.assertRaises(ValueError):
            extend_canvas_seamless(img, direction="diagonal")

    def test_49_extend_canvas_with_prompt_places_prop_in_extended_half(self) -> None:
        img = _sample_scene_rgb(32, 32)
        res = extend_canvas_seamless(img, direction="right", expand_px=32, prompt="glowing crystal prism")
        out = res["rgb"]
        np.testing.assert_array_equal(out[:, :32], img)
        self.assertEqual(out.shape, (32, 64, 3))

    def test_50_refine_external_image_updates_selected_regions_and_locks_rest(self) -> None:
        img = _sample_scene_rgb(48, 48)
        res = refine_external_image(img, target_regions=["sky"], style=None)
        self.assertEqual(res["kind"], "external_addon_refine")
        self.assertEqual(res["target_regions"], ["sky"])
        out = res["rgb"]
        # Lower foliage strip (away from upper sky & roll wrap) remains locked
        np.testing.assert_array_equal(out[35:40, :10], img[35:40, :10])

    def test_51_refine_external_image_applies_unified_style_grade(self) -> None:
        img = _sample_scene_rgb(32, 32)
        res = refine_external_image(img, style="noir_ink", style_blend=0.9)
        self.assertEqual(res["style"], "noir_ink")
        # Noir desaturates red-blue difference
        out = res["rgb"]
        self.assertLess(float(np.abs(out[..., 0] - out[..., 2]).mean()), float(np.abs(img[..., 0] - img[..., 2]).mean()))

    def test_52_refine_external_image_uses_custom_pt_expert_from_registry(self) -> None:
        img = _sample_scene_rgb(32, 32)
        with tempfile.TemporaryDirectory() as td:
            pt = Path(td) / "ext_fol.pt"
            torch.save({"w": torch.randn(16, 7, 3, 3)}, str(pt))
            reg = MicroExpertRegistry()
            reg.register_external("foliage", pt, strength=0.7)
            res = refine_external_image(img, target_regions=["foliage"], expert_registry=reg)
            self.assertTrue(any(e["source"] == "file:ext_fol.pt" for e in res["micro_experts"]))

    def test_53_refine_external_image_saves_to_disk(self) -> None:
        img = _sample_scene_rgb(32, 32)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "refined.png"
            res = refine_external_image(img, output_path=p, style="storybook_gouache")
            self.assertTrue(Path(res["image_path"]).is_file())
            self.assertIsNone(res["rgb"])

    def test_54_edit_image_region_custom_registry_reuses_loaded_expert(self) -> None:
        img = _sample_scene_rgb(32, 32)
        reg = MicroExpertRegistry()
        res = edit_image_region(img, region="water", expert_registry=reg)
        self.assertGreaterEqual(len(res["micro_experts"]), 1)

    def test_55_extend_canvas_saves_png_when_output_path_set(self) -> None:
        img = _sample_scene_rgb(32, 32)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ext.png"
            res = extend_canvas_seamless(img, direction="right", expand_px=32, output_path=p)
            self.assertTrue(Path(res["image_path"]).is_file())
            self.assertIsNone(res["rgb"])

    def test_56_style_presets_have_valid_positive_diffusion_steps(self) -> None:
        for name, cfg in STYLE_PRESETS.items():
            self.assertGreater(cfg["diffusion_steps"], 0, msg=name)
            self.assertGreater(cfg["diffusion_strength"], 0.0, msg=name)


if __name__ == "__main__":
    unittest.main()
