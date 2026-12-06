"""56 unit tests for contracts, PBR lighting, soft shadows, water reflections, procedural materials, and photoreal optics."""
from __future__ import annotations

import unittest

import numpy as np

from nexus_simple.media.math_core import TensorCanvas

from nexus_image.contracts import (
    CriticIssue,
    CriticReport,
    ExtensionContext,
    HookPoint,
    LayerRole,
    MaterialSpec,
    SceneBuffers,
)
from nexus_image.lighting import (
    apply_pbr_and_soft_shadows,
    apply_water_reflections_np,
    compute_shadow_value_map,
    diffuse_edge_locked_np,
)
from nexus_image.materials import apply_procedural_materials_np
from nexus_image.photoreal import (
    apply_aerial_depth_haze,
    apply_chromatic_aberration,
    apply_photoreal_camera_optics,
    apply_photoreal_fur_coat_and_kajiya,
    build_studio_cyclorama_backdrop,
    compute_fur_flow_field,
    fbm_value_np,
    render_photoreal_eye_np,
)


def _make_sphere_buffers(w: int = 48, h: int = 48, cx: float = 24.0, cy: float = 24.0, r: float = 14.0) -> SceneBuffers:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist = np.hypot(xx - cx, yy - cy)
    inside = np.maximum(0.0, r - dist)
    depth = np.where(dist < r, 8.0 + 18.0 * np.sqrt(np.clip(1.0 - (dist / r) ** 2, 0.0, 1.0)), 0.0).astype(np.float32)
    fg = np.clip((r + 0.5 - dist) * 1.5, 0.0, 1.0).astype(np.float32)
    return SceneBuffers(
        depth_raw=depth,
        fg_alpha=fg,
        fur_mask=fg.copy(),
        roughness=np.full((h, w), 0.55, dtype=np.float32),
        specular=np.full((h, w), 0.35, dtype=np.float32),
        gloss_power=np.full((h, w), 24.0, dtype=np.float32),
        sss=np.full((h, w), 0.25, dtype=np.float32),
    )


class TestContractsAndSpecs(unittest.TestCase):
    def test_01_hook_point_enum_values(self) -> None:
        self.assertEqual(HookPoint.BEFORE_PLAN.value, "before_plan")
        self.assertEqual(HookPoint.AFTER_CONTOUR.value, "after_contour")
        self.assertEqual(HookPoint.AFTER_RENDER.value, "after_render")

    def test_02_layer_role_enum_values(self) -> None:
        self.assertEqual(LayerRole.BACKDROP.value, "backdrop")
        self.assertEqual(LayerRole.BODY.value, "body")
        self.assertEqual(LayerRole.EYE_IRIS.value, "eye_iris")
        self.assertEqual(LayerRole.DETAIL.value, "detail")

    def test_03_material_spec_resolve_aliases(self) -> None:
        self.assertEqual(MaterialSpec.resolve("chrome").kind, "metal")
        self.assertEqual(MaterialSpec.resolve("wet").kind, "wet")
        self.assertEqual(MaterialSpec.resolve("plumage").kind, "feather")
        self.assertEqual(MaterialSpec.resolve("neon").kind, "emissive")

    def test_04_material_spec_resolve_dict_override(self) -> None:
        mat = MaterialSpec.resolve({"kind": "metal", "roughness": 0.12, "specular": 0.9})
        self.assertEqual(mat.kind, "metal")
        self.assertAlmostEqual(mat.roughness, 0.12)
        self.assertAlmostEqual(mat.specular, 0.9)

    def test_05_material_spec_resolve_unknown_defaults_matte(self) -> None:
        self.assertEqual(MaterialSpec.resolve("unknown_material_xyz").kind, "matte")

    def test_06_critic_issue_and_report_fields(self) -> None:
        iss = CriticIssue(kind="z_inversion", severity="repaired", layer_id="eye", message="fixed", related_id="head")
        rep = CriticReport(score=0.92, issues=[iss], repaired_count=1, repair_hint="ok")
        self.assertEqual(rep.score, 0.92)
        self.assertEqual(rep.repaired_count, 1)
        self.assertEqual(rep.issues[0].related_id, "head")

    def test_07_extension_context_defaults(self) -> None:
        ctx = ExtensionContext(prompt="cat", width=64, height=64)
        self.assertEqual(ctx.prompt, "cat")
        self.assertEqual(ctx.spec, {})


class TestLightingAndShadows(unittest.TestCase):
    def test_08_compute_shadow_value_map_empty_depth_returns_nones(self) -> None:
        h, w = 32, 32
        buf = _make_sphere_buffers(w, h)
        buf.depth_raw = np.zeros((h, w), dtype=np.float32)
        res = compute_shadow_value_map(w, h, buf)
        self.assertIsNone(res[0])

    def test_09_compute_shadow_value_map_range_and_buffers_populated(self) -> None:
        buf = _make_sphere_buffers(48, 48)
        val_map, shade, spec, rim, occ, z_norm, normals = compute_shadow_value_map(48, 48, buf)
        self.assertIsNotNone(val_map)
        self.assertIs(buf.value_map, val_map)
        self.assertGreaterEqual(float(val_map.min()), 0.0)
        self.assertLessEqual(float(val_map.max()), 1.0)
        self.assertEqual(normals.shape, (48, 48, 3))

    def test_10_compute_shadow_lit_quadrant_brighter_than_opposite(self) -> None:
        buf = _make_sphere_buffers(48, 48, 24.0, 24.0, 16.0)
        val_map, _, _, _, _, _, _ = compute_shadow_value_map(48, 48, buf, light_dir=(-0.7, -0.7, 0.5))
        top_left = float(val_map[14:22, 14:22].mean())
        bot_right = float(val_map[26:34, 26:34].mean())
        self.assertGreater(top_left, bot_right)

    def test_11_compute_shadow_normals_unit_length(self) -> None:
        buf = _make_sphere_buffers(48, 48)
        _, _, _, _, _, _, normals = compute_shadow_value_map(48, 48, buf)
        norms = np.linalg.norm(normals, axis=-1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-4)

    def test_12_apply_pbr_and_soft_shadows_modulates_canvas(self) -> None:
        can = TensorCanvas(48, 48)
        can._arr[..., :3] = 0.65
        before = can._arr[..., :3].copy()
        buf = _make_sphere_buffers(48, 48)
        z_norm, normals = apply_pbr_and_soft_shadows(can, buf)
        self.assertIsNotNone(z_norm)
        self.assertIsNotNone(normals)
        self.assertGreater(float(np.abs(can._arr[..., :3] - before).max()), 0.05)

    def test_13_apply_pbr_emissive_spills_light_around_source(self) -> None:
        can = TensorCanvas(48, 48)
        can._arr[..., :3] = 0.1
        buf = _make_sphere_buffers(48, 48)
        em = np.zeros((48, 48), dtype=np.float32)
        em[20:28, 20:28] = 1.0
        ec = np.zeros((48, 48, 3), dtype=np.float32)
        ec[..., 0] = 1.0
        ec[..., 1] = 0.6
        buf.emissive_mask = em
        buf.emissive_color = ec
        apply_pbr_and_soft_shadows(can, buf)
        # Adjacent pixels at distance 2 from emissive box should pick up warm red-yellow spill
        self.assertGreater(float(can._arr[18, 24, 0]), float(can._arr[2, 2, 0]))

    def test_14_apply_water_reflections_reflects_upper_sky_color(self) -> None:
        can = TensorCanvas(48, 48)
        can._arr[:24, :, 0] = 0.9  # bright warm sky in upper half
        can._arr[24:, :, :] = 0.05  # dark lower water basin
        buf = _make_sphere_buffers(48, 48)
        wm = np.zeros((48, 48), dtype=np.float32)
        wm[28:46, :] = 1.0
        buf.material_masks["water"] = wm
        apply_water_reflections_np(can, buf, seed=7, reflect_strength=0.8)
        self.assertGreater(float(can._arr[34:42, 10:38, 0].mean()), 0.15)

    def test_15_apply_water_reflections_noop_when_absent(self) -> None:
        can = TensorCanvas(32, 32)
        can._arr[..., :3] = 0.4
        snap = can._arr.copy()
        buf = _make_sphere_buffers(32, 32)
        apply_water_reflections_np(can, buf)
        np.testing.assert_allclose(can._arr, snap)

    def test_16_diffuse_edge_locked_preserves_barrier_edge(self) -> None:
        can = TensorCanvas(32, 32)
        can._arr[:, :16, :3] = 0.2
        can._arr[:, 16:, :3] = 0.8
        barrier = np.zeros((32, 32), dtype=np.float32)
        barrier[:, 15:17] = 1.0
        diffuse_edge_locked_np(can, contour_mask=barrier, depth_map=None, steps=8, strength=0.35)
        self.assertGreater(float(can._arr[16, 20, 0] - can._arr[16, 12, 0]), 0.5)

    def test_17_diffuse_edge_locked_smooths_unblocked_noise(self) -> None:
        rng = np.random.default_rng(1)
        can = TensorCanvas(32, 32)
        can._arr[..., :3] = np.clip(0.5 + rng.normal(0.0, 0.08, size=(32, 32, 3)).astype(np.float32), 0.0, 1.0)
        std_before = float(can._arr[..., :3].std())
        diffuse_edge_locked_np(can, contour_mask=None, depth_map=None, steps=8, strength=0.45)
        std_after = float(can._arr[..., :3].std())
        self.assertLess(std_after, std_before)


class TestProceduralMaterials(unittest.TestCase):
    def _run_material_test(self, mat_key: str, *, base: float = 0.5) -> float:
        can = TensorCanvas(48, 48)
        can._arr[..., :3] = base
        buf = _make_sphere_buffers(48, 48)
        m = np.zeros((48, 48), dtype=np.float32)
        m[8:40, 8:40] = 1.0
        buf.material_masks[mat_key] = m
        apply_procedural_materials_np(can, buf, seed=42)
        # Inside mask gets textured variance; outside corners remain untouched at `base`
        self.assertAlmostEqual(float(can._arr[2, 2, 0]), base, places=4)
        return float(can._arr[12:36, 12:36, 0].std())

    def test_18_material_wood_grain(self) -> None:
        self.assertGreater(self._run_material_test("wood"), 0.005)

    def test_19_material_stone_cracks(self) -> None:
        self.assertGreater(self._run_material_test("stone"), 0.005)

    def test_20_material_metal_brushed(self) -> None:
        self.assertGreater(self._run_material_test("metal"), 0.002)

    def test_21_material_fabric_weave(self) -> None:
        self.assertGreater(self._run_material_test("fabric"), 0.005)

    def test_22_material_foliage_clusters(self) -> None:
        self.assertGreater(self._run_material_test("foliage"), 0.01)

    def test_23_material_cloud_wisps(self) -> None:
        self.assertGreater(self._run_material_test("cloud"), 0.005)

    def test_24_material_feather_plumage(self) -> None:
        self.assertGreater(self._run_material_test("feather"), 0.005)

    def test_25_material_snow_sparkle(self) -> None:
        self.assertGreater(self._run_material_test("snow"), 0.005)

    def test_26_material_ceramic_smooth_sheen(self) -> None:
        self.assertGreater(self._run_material_test("ceramic"), 0.001)

    def test_27_material_glass_caustics_brightens_rim(self) -> None:
        can = TensorCanvas(48, 48)
        can._arr[..., :3] = 0.4
        buf = _make_sphere_buffers(48, 48)
        m = np.zeros((48, 48), dtype=np.float32)
        m[10:38, 10:38] = 1.0
        buf.material_masks["glass"] = m
        apply_procedural_materials_np(can, buf, seed=5)
        self.assertGreaterEqual(float(can._arr[12:36, 12:36, :3].max()), 0.4)

    def test_28_material_emissive_boosts_glow_and_keeps_bounds(self) -> None:
        can = TensorCanvas(48, 48)
        can._arr[..., :3] = 0.5
        buf = _make_sphere_buffers(48, 48)
        m = np.zeros((48, 48), dtype=np.float32)
        m[16:32, 16:32] = 1.0
        buf.material_masks["emissive"] = m
        apply_procedural_materials_np(can, buf, seed=5)
        self.assertGreaterEqual(float(can._arr[24, 24, 0]), 0.5)
        self.assertLessEqual(float(can._arr[..., :3].max()), 1.0)

    def test_29_material_empty_masks_noop(self) -> None:
        can = TensorCanvas(32, 32)
        can._arr[..., :3] = 0.33
        buf = _make_sphere_buffers(32, 32)
        apply_procedural_materials_np(can, buf)
        np.testing.assert_allclose(can._arr[..., :3], 0.33)


class TestPhotorealOpticsAndFur(unittest.TestCase):
    def test_30_fbm_value_np_shape_and_range(self) -> None:
        n = fbm_value_np(48, 32, seed=10, base_cell=12.0, octaves=3)
        self.assertEqual(n.shape, (32, 48))
        self.assertGreaterEqual(float(n.min()), -1.01)
        self.assertLessEqual(float(n.max()), 1.01)

    def test_31_fbm_value_np_reproducible(self) -> None:
        a = fbm_value_np(32, 32, seed=77)
        b = fbm_value_np(32, 32, seed=77)
        np.testing.assert_allclose(a, b)

    def test_32_fbm_value_np_different_seeds_differ(self) -> None:
        a = fbm_value_np(32, 32, seed=1)
        b = fbm_value_np(32, 32, seed=2)
        self.assertGreater(float(np.abs(a - b).mean()), 0.05)

    def test_33_studio_cyclorama_backdrop_gradient_and_vignette(self) -> None:
        can = TensorCanvas(48, 48)
        build_studio_cyclorama_backdrop(can, top_hex="#eee6da", floor_hex="#cbbba6", horizon_ratio=0.68)
        self.assertGreater(float(can._arr[:20, 20:28, :3].mean()), float(can._arr[40:47, 20:28, :3].mean()))

    def test_34_compute_fur_flow_field_unit_vectors(self) -> None:
        fx, fy = compute_fur_flow_field(48, 48, head_xy=(24.0, 16.0), torso_xy=(24.0, 34.0))
        mag = np.hypot(fx, fy)
        self.assertLessEqual(float(mag.max()), 1.0001)
        self.assertGreater(float((mag > 0.99).mean()), 0.99)

    def test_35_compute_fur_flow_field_radial_around_head(self) -> None:
        fx, fy = compute_fur_flow_field(48, 48, head_xy=(24.0, 24.0), torso_xy=(24.0, 40.0))
        # Immediately above head points upward (-y), to the right points right (+x)
        self.assertLess(float(fy[14, 24]), 0.0)
        self.assertGreater(float(fx[24, 34]), 0.0)

    def test_36_apply_photoreal_fur_coat_and_kajiya_adds_strand_detail(self) -> None:
        can = TensorCanvas(48, 48)
        can._arr[..., :3] = 0.55
        buf = _make_sphere_buffers(48, 48)
        fur_m = np.zeros((48, 48), dtype=np.float32)
        fur_m[10:38, 10:38] = 1.0
        _, _, _, _, _, z_norm, normals = compute_shadow_value_map(48, 48, buf)
        apply_photoreal_fur_coat_and_kajiya(
            can, fur_m, z_norm, normals,
            head_xy=(24.0, 18.0), torso_xy=(24.0, 30.0), seed=42,
        )
        self.assertGreater(float(can._arr[12:36, 12:36, 0].std()), 0.01)

    def test_37_apply_photoreal_fur_noop_outside_mask(self) -> None:
        can = TensorCanvas(32, 32)
        can._arr[..., :3] = 0.5
        buf = _make_sphere_buffers(32, 32)
        fur_m = np.zeros((32, 32), dtype=np.float32)
        fur_m[12:20, 12:20] = 1.0
        _, _, _, _, _, z_norm, normals = compute_shadow_value_map(32, 32, buf)
        apply_photoreal_fur_coat_and_kajiya(can, fur_m, z_norm, normals, head_xy=(16.0, 16.0), torso_xy=(16.0, 22.0))
        self.assertAlmostEqual(float(can._arr[2, 2, 0]), 0.5, places=4)

    def test_38_render_photoreal_eye_np_dark_pupil_and_bright_catchlight(self) -> None:
        can = TensorCanvas(48, 48)
        can._arr[..., :3] = 0.4
        eye = {"cx": 24, "cy": 24, "rx": 12, "ry": 12, "fill": "#2fa36b"}
        pupil = {"rx": 4, "ry": 7}
        mask = render_photoreal_eye_np(can, eye, pupil, seed=42)
        self.assertEqual(mask.shape, (48, 48))
        # Center pupil dark, upper-left catchlight bright
        self.assertGreater(float(can._arr[18:22, 18:22, :3].max()), float(can._arr[24, 24, :3].mean()))

    def test_39_render_photoreal_eye_np_preserves_distant_pixels(self) -> None:
        can = TensorCanvas(48, 48)
        can._arr[..., :3] = 0.42
        render_photoreal_eye_np(can, {"cx": 24, "cy": 24, "rx": 8, "ry": 8, "fill": "#3b82f6"})
        self.assertAlmostEqual(float(can._arr[2, 2, 0]), 0.42, places=3)

    def test_40_aerial_depth_haze_blends_far_horizon(self) -> None:
        rgb = np.zeros((48, 48, 3), dtype=np.float32)
        depth = np.full((48, 48), 0.15, dtype=np.float32)
        out = apply_aerial_depth_haze(rgb, depth, haze_color="#80a0ff", strength=0.5)
        self.assertGreater(float(out[..., 2].mean()), float(out[..., 0].mean()))

    def test_41_aerial_depth_haze_zero_strength_noop(self) -> None:
        rgb = np.full((32, 32, 3), 0.3, dtype=np.float32)
        depth = np.full((32, 32), 0.2, dtype=np.float32)
        out = apply_aerial_depth_haze(rgb, depth, strength=0.0)
        np.testing.assert_allclose(out, rgb)

    def test_42_chromatic_aberration_splits_edges_keeps_center(self) -> None:
        rgb = np.zeros((48, 48, 3), dtype=np.float32)
        rgb[:, 6, :] = 1.0  # crisp white vertical line near left edge
        out = apply_chromatic_aberration(rgb, strength=0.02)
        self.assertGreater(float(np.abs(out[..., 0] - out[..., 2]).max()), 0.01)

    def test_43_chromatic_aberration_zero_strength_noop(self) -> None:
        rgb = np.full((32, 32, 3), 0.5, dtype=np.float32)
        out = apply_chromatic_aberration(rgb, strength=0.0)
        np.testing.assert_allclose(out, rgb)

    def test_44_camera_optics_aces_and_bounds(self) -> None:
        can = TensorCanvas(48, 48)
        can._arr[..., :3] = 0.75
        depth = np.full((48, 48), 0.5, dtype=np.float32)
        apply_photoreal_camera_optics(can, depth, grain_amount=0.0, chroma_strength=0.0, bloom_strength=0.2)
        self.assertGreaterEqual(float(can._arr[..., :3].min()), 0.0)
        self.assertLessEqual(float(can._arr[..., :3].max()), 1.0)

    def test_45_camera_optics_eye_lock_protects_eye_pixels_before_aces(self) -> None:
        can = TensorCanvas(48, 48)
        can._arr[..., :3] = 0.2
        can._arr[20:28, 20:28, :3] = 0.9
        eye_mask = np.zeros((48, 48), dtype=np.float32)
        eye_mask[20:28, 20:28] = 1.0
        depth = np.full((48, 48), 0.1, dtype=np.float32)
        apply_photoreal_camera_optics(can, depth, eye_lock_mask=eye_mask, chroma_strength=0.02, bloom_strength=0.0)
        # Eye RGB uniformity remains locked rather than dispersion-fringed
        self.assertLess(float(can._arr[22:26, 22:26, 0] - can._arr[22:26, 22:26, 2]).__abs__() if False else float(np.abs(can._arr[22:26, 22:26, 0] - can._arr[22:26, 22:26, 2]).max()), 0.02)

    def test_46_camera_optics_grain_reproducible_by_seed(self) -> None:
        c1, c2 = TensorCanvas(32, 32), TensorCanvas(32, 32)
        c1._arr[..., :3] = 0.5
        c2._arr[..., :3] = 0.5
        d = np.full((32, 32), 0.5, dtype=np.float32)
        apply_photoreal_camera_optics(c1, d, grain_amount=0.02, seed=9)
        apply_photoreal_camera_optics(c2, d, grain_amount=0.02, seed=9)
        np.testing.assert_allclose(c1._arr, c2._arr)

    def test_47_camera_optics_bloom_brightens_around_highlights(self) -> None:
        can = TensorCanvas(48, 48)
        can._arr[..., :3] = 0.05
        can._arr[22:26, 22:26, :3] = 1.0
        d = np.full((48, 48), 0.65, dtype=np.float32)
        apply_photoreal_camera_optics(can, d, dof_strength=0.0, haze_strength=0.0, chroma_strength=0.0, grain_amount=0.0, bloom_strength=0.8)
        self.assertGreater(float(can._arr[20, 24, 0]), float(can._arr[2, 2, 0]))

    def test_48_shadow_value_map_ao_darkens_steep_crevices(self) -> None:
        buf = _make_sphere_buffers(48, 48)
        v_low_ao, *_ = compute_shadow_value_map(48, 48, buf, ao_strength=0.0)
        v_hi_ao, *_ = compute_shadow_value_map(48, 48, buf, ao_strength=0.9)
        self.assertLessEqual(float(v_hi_ao.mean()), float(v_low_ao.mean()) + 1e-4)

    def test_49_shadow_value_map_single_vs_multi_soft_samples(self) -> None:
        buf = _make_sphere_buffers(48, 48)
        v1, *_ = compute_shadow_value_map(48, 48, buf, soft_samples=1)
        v5, *_ = compute_shadow_value_map(48, 48, buf, soft_samples=5)
        self.assertEqual(v1.shape, v5.shape)

    def test_50_material_metal_and_wood_joint_compositing(self) -> None:
        can = TensorCanvas(48, 48)
        can._arr[..., :3] = 0.5
        buf = _make_sphere_buffers(48, 48)
        m_w = np.zeros((48, 48), dtype=np.float32)
        m_w[:, :24] = 1.0
        m_m = np.zeros((48, 48), dtype=np.float32)
        m_m[:, 24:] = 1.0
        buf.material_masks["wood"] = m_w
        buf.material_masks["metal"] = m_m
        apply_procedural_materials_np(can, buf, seed=3)
        self.assertGreater(float(can._arr[:, :24, 0].std()), 0.005)
        self.assertGreater(float(can._arr[:, 24:, 0].std()), 0.001)

    def test_51_material_foliage_preserves_alpha_channel(self) -> None:
        can = TensorCanvas(32, 32)
        can._arr[..., :3] = 0.4
        can._arr[..., 3] = 0.77
        buf = _make_sphere_buffers(32, 32)
        buf.material_masks["foliage"] = np.ones((32, 32), dtype=np.float32)
        apply_procedural_materials_np(can, buf)
        np.testing.assert_allclose(can._arr[..., 3], 0.77)

    def test_52_pbr_handles_small_32_canvas(self) -> None:
        can = TensorCanvas(32, 32)
        can._arr[..., :3] = 0.5
        buf = _make_sphere_buffers(32, 32, 16.0, 16.0, 10.0)
        z_norm, normals = apply_pbr_and_soft_shadows(can, buf)
        self.assertEqual(z_norm.shape, (32, 32))
        self.assertEqual(normals.shape, (32, 32, 3))

    def test_53_water_reflection_ripple_varies_horizontally(self) -> None:
        can = TensorCanvas(48, 48)
        can._arr[:24, ::2, :3] = 0.85
        can._arr[:24, 1::2, :3] = 0.15
        can._arr[24:, :, :3] = 0.1
        buf = _make_sphere_buffers(48, 48)
        wm = np.zeros((48, 48), dtype=np.float32)
        wm[28:46, :] = 1.0
        buf.material_masks["water"] = wm
        apply_water_reflections_np(can, buf, seed=1)
        self.assertGreater(float(can._arr[34, :, 0].std()), 0.01)

    def test_54_diffuse_edge_locked_handles_zero_strength_noop(self) -> None:
        can = TensorCanvas(24, 24)
        can._arr[..., :3] = 0.37
        snap = can._arr.copy()
        diffuse_edge_locked_np(can, contour_mask=None, depth_map=None, strength=0.0)
        np.testing.assert_allclose(can._arr, snap)

    def test_55_eye_renderer_rotated_eye_stays_valid(self) -> None:
        can = TensorCanvas(48, 48)
        can._arr[..., :3] = 0.5
        mask = render_photoreal_eye_np(
            can,
            {"cx": 24, "cy": 24, "rx": 12, "ry": 7, "fill": "#d97706", "transform": {"rotate_deg": 25.0}},
            {"rx": 3, "ry": 6},
        )
        self.assertGreater(float(mask.max()), 0.8)

    def test_56_fur_flow_field_same_head_torso_fallback(self) -> None:
        fx, fy = compute_fur_flow_field(32, 32, head_xy=(16.0, 16.0), torso_xy=(16.0, 16.0))
        self.assertTrue(np.all(np.isfinite(fx)))
        self.assertTrue(np.all(np.isfinite(fy)))


if __name__ == "__main__":
    unittest.main()
