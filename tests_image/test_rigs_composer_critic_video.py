"""56 unit tests for RigLibrary, MemoryRigBridge, ai_composer, ContourCritic, and video_pro."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from nexus_simple import NexusMemory

from nexus_image.ai_composer import (
    PREFAB_EXPANDERS,
    detect_environment_from_prompt,
    detect_prefabs_from_prompt,
    expand_ai_scene_spec,
)
from nexus_image.contracts import ExtensionContext
from nexus_image.critic import ContourCritic
from nexus_image.rigs import MemoryRigBridge, RigLibrary, _extract_param_hints_from_text
from nexus_image.video_pro import (
    _apply_bone_motion,
    _audio_amp_at_progress,
    _infer_default_motions,
    _interpolate_keyframes,
    render_video_pro,
)


class TestRigLibraryAndMemoryBridge(unittest.TestCase):
    def test_01_list_rigs_contains_all_five_rigs(self) -> None:
        rigs = {r["rig"] for r in RigLibrary.list_rigs()}
        self.assertEqual(rigs, {"cat_sitting", "fox_sitting", "owl_perched", "robot_mascot", "tree_oak"})

    def test_02_detect_rig_cat_en_and_ru(self) -> None:
        self.assertEqual(RigLibrary.detect_rig_from_prompt("cute orange cat"), "cat_sitting")
        self.assertEqual(RigLibrary.detect_rig_from_prompt("рыжий котёнок"), "cat_sitting")

    def test_03_detect_rig_owl_en_and_ru(self) -> None:
        self.assertEqual(RigLibrary.detect_rig_from_prompt("snowy owl on branch"), "owl_perched")
        self.assertEqual(RigLibrary.detect_rig_from_prompt("полярная сова"), "owl_perched")

    def test_04_detect_rig_fox_and_robot(self) -> None:
        self.assertEqual(RigLibrary.detect_rig_from_prompt("arctic fox"), "fox_sitting")
        self.assertEqual(RigLibrary.detect_rig_from_prompt("friendly robot"), "robot_mascot")

    def test_05_detect_rig_oak_excludes_pine_forest(self) -> None:
        self.assertEqual(RigLibrary.detect_rig_from_prompt("giant oak tree"), "tree_oak")
        self.assertIsNone(RigLibrary.detect_rig_from_prompt("cottage in a pine forest"))

    def test_06_instantiate_cat_has_hierarchical_bones(self) -> None:
        spec = RigLibrary.instantiate("cat_sitting", width=128, height=128)
        ids = {l["id"] for l in spec["layers"]}
        self.assertIn("torso", ids)
        self.assertIn("head", ids)
        head = next(l for l in spec["layers"] if l["id"] == "head")
        self.assertEqual(head.get("parent"), "torso")

    def test_07_instantiate_cat_collar_option(self) -> None:
        without = RigLibrary.instantiate("cat_sitting", params={"collar": False})
        with_c = RigLibrary.instantiate("cat_sitting", params={"collar": True, "collar_color": "#dc2626"})
        self.assertGreater(len(with_c["layers"]), len(without["layers"]))

    def test_08_instantiate_fox_sitting(self) -> None:
        spec = RigLibrary.instantiate("fox_sitting", width=64, height=64)
        self.assertEqual(spec["rig"], "fox_sitting")
        self.assertTrue(any(l["id"] == "tail_tip_glow" for l in spec["layers"]))

    def test_09_instantiate_owl_perched(self) -> None:
        spec = RigLibrary.instantiate("owl_perched", width=64, height=64)
        self.assertEqual(spec["rig"], "owl_perched")
        self.assertGreater(len(spec["layers"]), 10)

    def test_10_instantiate_robot_mascot(self) -> None:
        spec = RigLibrary.instantiate("robot_mascot", width=64, height=64)
        self.assertEqual(spec["rig"], "robot_mascot")

    def test_11_instantiate_tree_oak(self) -> None:
        spec = RigLibrary.instantiate("tree_oak", width=64, height=64)
        self.assertEqual(spec["rig"], "tree_oak")

    def test_12_extract_param_hints_coat_and_eye(self) -> None:
        hints = _extract_param_hints_from_text("black cat with emerald eyes")
        self.assertEqual(hints["coat_color"], "#262a33")
        self.assertEqual(hints["eye_color"], "#2fa36b")

    def test_13_extract_param_hints_collar_does_not_steal_eye_color(self) -> None:
        hints = _extract_param_hints_from_text("white cat wearing a red collar sitting on a wooden chair with blue eyes")
        self.assertTrue(hints["collar"])
        self.assertEqual(hints["collar_color"], "#dc2626")
        self.assertEqual(hints["eye_color"], "#2589e6")

    def test_14_extract_param_hints_pose_and_hex(self) -> None:
        hints = _extract_param_hints_from_text("curious #abcdef cat tail up")
        self.assertLess(hints["head_tilt_deg"], 0.0)
        self.assertGreater(hints["tail_angle_deg"], 0.0)
        self.assertEqual(hints["coat_color"], "#abcdef")

    def test_15_memory_rig_bridge_save_and_recall(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with NexusMemory(save_dir=td) as mem:
                bridge = MemoryRigBridge()
                ctx = ExtensionContext(
                    prompt="ginger cat",
                    width=128,
                    height=128,
                    spec={"rig": "cat_sitting", "rig_params": {"coat_color": "#d97326"}},
                    result={"image_path": "out.png"},
                )
                bridge.save_scene(mem, ctx)
                recalled = bridge.recall(mem, "same cat with blue eyes")
                self.assertIsNotNone(recalled["last_scene"])
                self.assertEqual(recalled["last_scene"]["rig"], "cat_sitting")

    def test_16_memory_rig_bridge_none_memory_safe(self) -> None:
        bridge = MemoryRigBridge()
        recalled = bridge.recall(None, "owl")
        self.assertEqual(recalled["detected_rig"], "owl_perched")
        self.assertIsNone(recalled["last_scene"])


class TestAIComposer(unittest.TestCase):
    def test_17_prefab_expanders_all_registered(self) -> None:
        for key in ("mug_ceramic", "house_cottage", "lantern_glow", "pine_tree", "pond_water", "moon_crescent", "stone_rock", "cloud_puff", "crystal_prism", "city_skyline", "aurora_ribbon", "galaxy_nebula", "flower_garden"):
            self.assertIn(key, PREFAB_EXPANDERS)

    def test_18_detect_environment_cosmos_and_city_ru_en(self) -> None:
        self.assertEqual(detect_environment_from_prompt("spiral galaxy in deep cosmos"), "cosmos")
        self.assertEqual(detect_environment_from_prompt("ночной мегаполис с небоскребами"), "cyber_city")

    def test_19_detect_environment_sunset_winter_forest(self) -> None:
        self.assertEqual(detect_environment_from_prompt("warm sunset landscape"), "sunset")
        self.assertEqual(detect_environment_from_prompt("зимний лес и снег"), "winter_snow")
        self.assertEqual(detect_environment_from_prompt("sunny forest meadow"), "forest_day")

    def test_20_detect_environment_aurora_returns_night_neon(self) -> None:
        self.assertEqual(detect_environment_from_prompt("northern lights aurora"), "night_neon")

    def test_21_detect_environment_unknown_returns_none(self) -> None:
        self.assertIsNone(detect_environment_from_prompt("plain cube object"))

    def test_22_detect_prefabs_coffee_mug_with_steam(self) -> None:
        pfs = detect_prefabs_from_prompt("steaming coffee mug")
        self.assertTrue(any(p["type"] == "mug_ceramic" for p in pfs))

    def test_23_detect_prefabs_cottage_lantern_pine_lake(self) -> None:
        pfs = detect_prefabs_from_prompt("cozy house cottage with lantern, pine trees and lake")
        types = {p["type"] for p in pfs}
        self.assertTrue({"house_cottage", "lantern_glow", "pine_tree", "pond_water"}.issubset(types))

    def test_24_detect_prefabs_nebula_does_not_trigger_clouds(self) -> None:
        pfs = detect_prefabs_from_prompt("космическая туманность и галактика")
        types = {p["type"] for p in pfs}
        self.assertIn("galaxy_nebula", types)
        self.assertNotIn("cloud_puff", types)

    def test_25_detect_prefabs_flowers_and_crystal(self) -> None:
        pfs = detect_prefabs_from_prompt("glowing crystal prism in flower garden")
        types = {p["type"] for p in pfs}
        self.assertIn("crystal_prism", types)
        self.assertIn("flower_garden", types)

    def test_26_expand_ai_scene_spec_with_rig_and_props_avoids_center_collision(self) -> None:
        spec = expand_ai_scene_spec(
            {
                "rig": "owl_perched",
                "environment": "night_neon",
                "prefabs": [{"type": "lantern_glow", "x": 0.50, "y": 0.55}],
            },
            width=64,
            height=64,
        )
        self.assertEqual(spec["rig"], "owl_perched")
        post = next(l for l in spec["layers"] if l["id"] == "lantern_post")
        # Prop was pushed aside from center [0.32..0.68] to keep hero unobstructed
        self.assertNotAlmostEqual(float(post["x1"]), 0.50, delta=0.05)

    def test_27_expand_ai_scene_spec_preserves_extra_layers(self) -> None:
        spec = expand_ai_scene_spec(
            {"environment": "studio", "extra_layers": [{"id": "custom_orb", "op": "circle", "cx": 0.5, "cy": 0.5, "r": 0.1, "fill": "#ff0000"}]},
            width=48,
            height=48,
        )
        self.assertTrue(any(l["id"] == "custom_orb" for l in spec["layers"]))

    def test_28_expand_mug_ceramic_includes_csg_subtract_handle(self) -> None:
        layers = PREFAB_EXPANDERS["mug_ceramic"]({"steam": True})
        self.assertTrue(any(l.get("csg") == "subtract" for l in layers))
        self.assertTrue(any(l.get("material") == "cloud" for l in layers))

    def test_29_expand_house_cottage_includes_emissive_windows(self) -> None:
        layers = PREFAB_EXPANDERS["house_cottage"]({})
        self.assertTrue(any(l.get("material") == "emissive" for l in layers))
        self.assertTrue(any(l.get("material") == "snow" for l in layers))

    def test_30_expand_crystal_prism_and_pond_water(self) -> None:
        cry = PREFAB_EXPANDERS["crystal_prism"]({})
        pond = PREFAB_EXPANDERS["pond_water"]({})
        self.assertGreaterEqual(len(cry), 2)
        self.assertTrue(any(l.get("material") == "water" for l in pond))


class TestContourCritic(unittest.TestCase):
    def setUp(self) -> None:
        self.critic = ContourCritic()

    def test_31_clean_scene_gets_high_score_zero_issues(self) -> None:
        layers = [
            {"id": "backdrop", "op": "rect", "x": 0, "y": 0, "w": 100, "h": 100, "z": -1000, "fill": "#111"},
            {"id": "ball", "op": "circle", "cx": 50, "cy": 50, "r": 15, "z": 10, "fill": "#f00"},
        ]
        repaired, rep = self.critic.analyze_and_repair(layers, 100, 100)
        self.assertGreaterEqual(rep.score, 0.99)
        self.assertEqual(rep.repaired_count, 0)
        self.assertEqual(len(repaired), 2)

    def test_32_repairs_backdrop_3d_leak_group_and_positive_z(self) -> None:
        layers = [
            {"id": "sky_bg", "op": "gradient", "x": 0, "y": 0, "w": 100, "h": 100, "group": "cat", "z": 20, "fill": "#222"},
        ]
        repaired, rep = self.critic.analyze_and_repair(layers, 100, 100, auto_repair=True)
        self.assertNotIn("group", repaired[0])
        self.assertLessEqual(repaired[0]["z"], -500.0)
        self.assertEqual(rep.repaired_count, 1)
        self.assertEqual(rep.issues[0].kind, "backdrop_3d_leak")

    def test_33_detects_backdrop_leak_without_mutating_when_auto_repair_false(self) -> None:
        layers = [{"id": "sky_bg", "op": "rect", "x": 0, "y": 0, "w": 100, "h": 100, "group": "g", "z": 15, "fill": "#222"}]
        out, rep = self.critic.analyze_and_repair(layers, 100, 100, auto_repair=False)
        self.assertEqual(out[0]["group"], "g")
        self.assertEqual(rep.repaired_count, 0)
        self.assertEqual(rep.issues[0].severity, "warning")

    def test_34_repairs_out_of_bounds_layer_back_inside_canvas(self) -> None:
        layers = [{"id": "orb", "op": "circle", "cx": 500, "cy": 500, "r": 10, "z": 10, "fill": "#fff"}]
        repaired, rep = self.critic.analyze_and_repair(layers, 100, 100, auto_repair=True)
        self.assertTrue(any(i.kind == "out_of_bounds" for i in rep.issues))
        self.assertIn("transform", repaired[0])

    def test_35_repairs_low_moon_celestial_overlap(self) -> None:
        layers = [{"id": "moon", "op": "crescent", "cx": 50, "cy": 75, "r": 10, "z": 10, "fill": "#fde047"}]
        repaired, rep = self.critic.analyze_and_repair(layers, 100, 100, auto_repair=True)
        self.assertTrue(any(i.kind == "celestial_overlap" for i in rep.issues))
        self.assertLess(repaired[0]["cy"], 35.0)

    def test_36_celestial_guard_skips_water_reflection_moon(self) -> None:
        layers = [{"id": "moon_reflect", "op": "ellipse", "cx": 50, "cy": 82, "rx": 8, "ry": 3, "z": 10, "fill": "#fde047"}]
        _, rep = self.critic.analyze_and_repair(layers, 100, 100, auto_repair=True)
        self.assertFalse(any(i.kind == "celestial_overlap" for i in rep.issues))

    def test_37_repairs_small_detail_occlusion_behind_large_parent(self) -> None:
        layers = [
            {"id": "head", "op": "ellipse", "cx": 50, "cy": 50, "rx": 30, "ry": 30, "z": 30, "fill": "#aaa"},
            {"id": "eye_l", "op": "circle", "cx": 45, "cy": 48, "r": 5, "z": 10, "fill": "#0f0"},
        ]
        repaired, rep = self.critic.analyze_and_repair(layers, 100, 100, auto_repair=True)
        head = next(l for l in repaired if l["id"] == "head")
        eye = next(l for l in repaired if l["id"] == "eye_l")
        self.assertGreater(eye["z"], head["z"])
        self.assertGreaterEqual(rep.repaired_count, 1)

    def test_38_preserves_caller_input_list_immutably(self) -> None:
        layers = [{"id": "moon", "op": "crescent", "cx": 50, "cy": 80, "r": 8, "z": 5, "fill": "#ff0"}]
        self.critic.analyze_and_repair(layers, 100, 100, auto_repair=True)
        self.assertEqual(layers[0]["cy"], 80)

    def test_39_assigns_default_id_and_z_when_missing(self) -> None:
        repaired, _ = self.critic.analyze_and_repair([{"op": "circle", "cx": 30, "cy": 30, "r": 8, "fill": "#fff"}], 100, 100)
        self.assertEqual(repaired[0]["id"], "el_1")
        self.assertIn("z", repaired[0])

    def test_40_ignores_non_dict_entries(self) -> None:
        repaired, _ = self.critic.analyze_and_repair(["bad", {"id": "ok", "op": "circle", "cx": 20, "cy": 20, "r": 5, "fill": "#fff"}], 64, 64)  # type: ignore[list-item]
        self.assertEqual(len(repaired), 1)


class TestVideoProAnimation(unittest.TestCase):
    def test_41_interpolate_keyframes_clamps_before_first(self) -> None:
        kfs = [{"t": 1.0, "rotate_deg": 20.0}, {"t": 2.0, "rotate_deg": 40.0}]
        self.assertEqual(_interpolate_keyframes(kfs, 0.2, "rotate_deg", 0.0), 20.0)

    def test_42_interpolate_keyframes_clamps_after_last(self) -> None:
        kfs = [{"t": 0.0, "tx": 10.0}, {"t": 1.0, "tx": 30.0}]
        self.assertEqual(_interpolate_keyframes(kfs, 5.0, "tx", 0.0), 30.0)

    def test_43_interpolate_keyframes_midpoint(self) -> None:
        kfs = [{"t": 0.0, "tx": 0.0, "easing": "linear"}, {"t": 1.0, "tx": 100.0, "easing": "linear"}]
        self.assertAlmostEqual(_interpolate_keyframes(kfs, 0.5, "tx", 0.0), 50.0, places=2)

    def test_44_interpolate_keyframes_missing_field_uses_default(self) -> None:
        self.assertEqual(_interpolate_keyframes([{"t": 0.0, "tx": 5.0}], 0.5, "rotate_deg", -3.0), -3.0)

    def test_45_audio_amp_empty_returns_zero(self) -> None:
        self.assertEqual(_audio_amp_at_progress([], 0.5), 0.0)

    def test_46_audio_amp_interpolates_bins(self) -> None:
        val = _audio_amp_at_progress([0.0, 1.0, 0.0], 0.5)
        self.assertGreater(val, 0.0)
        self.assertLessEqual(val, 1.0)

    def test_47_apply_bone_motion_oscillate_updates_transform(self) -> None:
        layers = [{"id": "head", "op": "circle", "cx": 16, "cy": 16, "r": 6}]
        out = _apply_bone_motion(layers, {"head": {"oscillate": {"rotate_deg": 15.0, "hz": 1.0}}}, t=0.25, duration_s=1.0, audio_amp=0.0)
        self.assertAlmostEqual(out[0]["transform"]["rotate_deg"], 15.0, places=3)

    def test_48_apply_bone_motion_audio_reactive_scale(self) -> None:
        layers = [{"id": "crystal_1", "op": "circle", "cx": 16, "cy": 16, "r": 5}]
        out = _apply_bone_motion(layers, {"crystal_1": {"audio_scale": 0.5}}, t=0.0, duration_s=1.0, audio_amp=0.8)
        self.assertAlmostEqual(out[0]["transform"]["scale"], 1.4, places=4)

    def test_49_apply_bone_motion_does_not_mutate_input(self) -> None:
        layers = [{"id": "head", "op": "circle", "cx": 16, "cy": 16, "r": 6}]
        _apply_bone_motion(layers, {"head": {"oscillate": {"rotate_deg": 10.0, "hz": 1.0}}}, t=0.25, duration_s=1.0, audio_amp=0.0)
        self.assertNotIn("transform", layers[0])

    def test_50_infer_default_motions_detects_crystal_lantern_cloud(self) -> None:
        layers = [{"id": "crystal_orb"}, {"id": "lantern_top"}, {"id": "cloud_puff_1"}]
        m = _infer_default_motions(layers, coord_mode="normalized", h=64)
        self.assertIn("crystal_orb", m)
        self.assertIn("lantern_top", m)
        self.assertIn("cloud_puff_1", m)

    def test_51_render_video_pro_apng_creates_valid_files(self) -> None:
        spec = {
            "width": 32,
            "height": 32,
            "fps": 4,
            "duration_s": 0.5,
            "coord_mode": "normalized",
            "render_quality": "pro",
            "diffusion": {"enabled": False},
            "layers": [{"id": "head", "op": "circle", "cx": 0.5, "cy": 0.5, "r": 0.25, "fill": "#e88a3e"}],
        }
        with tempfile.TemporaryDirectory() as td:
            res = render_video_pro(spec, output_dir=td, stem="mini_apng", video_format="apng")
            self.assertEqual(res["frame_count"], 2)
            self.assertTrue(Path(res["video_path"]).is_file())
            self.assertTrue(Path(res["contour_image_path"]).is_file())
            self.assertTrue(Path(res["contour_dataset_path"]).is_file())
            self.assertIsNone(res["avi_path"])

    def test_52_render_video_pro_avi_and_audio_sync(self) -> None:
        spec = {
            "width": 24,
            "height": 24,
            "fps": 4,
            "duration_s": 0.5,
            "coord_mode": "normalized",
            "render_quality": "pro",
            "diffusion": {"enabled": False},
            "layers": [{"id": "crystal_orb", "op": "circle", "cx": 0.5, "cy": 0.5, "r": 0.2, "fill": "#38bdf8"}],
        }
        with tempfile.TemporaryDirectory() as td:
            res = render_video_pro(
                spec,
                output_dir=td,
                stem="mini_both",
                video_format="both",
                audio_contour={"envelope_bins_24": [0.2, 0.9, 0.4]},
            )
            self.assertTrue(res["audio_synced"])
            self.assertTrue(Path(res["video_path"]).is_file())
            self.assertTrue(Path(res["avi_path"]).is_file())

    def test_53_video_pro_uses_custom_bone_keyframes(self) -> None:
        spec = {
            "width": 24,
            "height": 24,
            "fps": 4,
            "duration_s": 0.5,
            "coord_mode": "normalized",
            "render_quality": "pro",
            "diffusion": {"enabled": False},
            "layers": [{"id": "head", "op": "circle", "cx": 0.5, "cy": 0.5, "r": 0.2, "fill": "#f80"}],
            "bone_motions": {"head": {"keyframes": [{"t": 0.0, "tx": -0.1}, {"t": 0.5, "tx": 0.1}]}},
        }
        with tempfile.TemporaryDirectory() as td:
            res = render_video_pro(spec, output_dir=td, stem="kf", video_format="apng")
            self.assertEqual(res["kind"], "video_pro")

    def test_54_composer_prefers_user_specified_environment_over_default(self) -> None:
        spec = expand_ai_scene_spec({"environment": "cosmos", "prefabs": []}, width=48, height=48)
        self.assertEqual(spec["environment"], "cosmos")

    def test_55_detect_prefabs_russian_moon_and_rock(self) -> None:
        pfs = detect_prefabs_from_prompt("золотая луна над валуном")
        types = {p["type"] for p in pfs}
        self.assertIn("moon_crescent", types)
        self.assertIn("stone_rock", types)

    def test_56_critic_report_score_decreases_with_issues(self) -> None:
        critic = ContourCritic()
        clean = [{"id": "c", "op": "circle", "cx": 50, "cy": 50, "r": 10, "z": 5, "fill": "#fff"}]
        noisy = [
            {"id": "bg", "op": "rect", "x": 0, "y": 0, "w": 100, "h": 100, "group": "x", "z": 50, "fill": "#000"},
            {"id": "moon", "op": "crescent", "cx": 50, "cy": 80, "r": 8, "z": 5, "fill": "#ff0"},
        ]
        _, r_clean = critic.analyze_and_repair(clean, 100, 100)
        _, r_noisy = critic.analyze_and_repair(noisy, 100, 100)
        self.assertGreater(r_clean.score, r_noisy.score)


if __name__ == "__main__":
    unittest.main()
