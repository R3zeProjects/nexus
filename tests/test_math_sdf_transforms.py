"""64 unit tests for 3D transforms, coordinate normalization, 2D Euclidean SDF primitives, CSG, and environment shaders."""
from __future__ import annotations

import math
import unittest

import numpy as np

from nexus_simple.media.math_core import TensorCanvas

from nexus_image.modeling import (
    ENVIRONMENT_PRESETS,
    build_environment_backdrop,
    csg_intersect,
    csg_subtract,
    render_aurora_sky_np,
    render_galaxy_nebula_np,
    sdf_blob_np,
    sdf_lathe_profile_np,
)
from nexus_image.sdf import sdf_primitive_2d_np
from nexus_image.transforms import (
    expand_layer_for_stage1,
    is_backdrop_layer,
    layer_pivot,
    mat3_from_mat4_2d,
    mat4_apply_point,
    mat4_identity,
    mat4_mul,
    mat4_trs_euler,
    project_point_persp,
    resolve_layer_role,
    solve_rig_hierarchy,
)


def _xy(w: int = 48, h: int = 48):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return xx, yy


class TestTransformsAndHierarchy(unittest.TestCase):
    def test_01_mat4_identity_diagonal(self) -> None:
        m = mat4_identity()
        self.assertEqual(len(m), 4)
        for i in range(4):
            for j in range(4):
                self.assertEqual(m[i][j], 1.0 if i == j else 0.0)

    def test_02_mat4_apply_point_identity(self) -> None:
        pt = mat4_apply_point(mat4_identity(), 3.5, -2.0, 7.25)
        self.assertEqual(pt, (3.5, -2.0, 7.25))

    def test_03_mat4_trs_pure_translation(self) -> None:
        m = mat4_trs_euler(tx=10.0, ty=-5.0, tz=2.0)
        self.assertEqual(mat4_apply_point(m, 1.0, 2.0, 3.0), (11.0, -3.0, 5.0))

    def test_04_mat4_trs_uniform_scale(self) -> None:
        m = mat4_trs_euler(sx=2.0, sy=3.0, sz=4.0)
        self.assertEqual(mat4_apply_point(m, 2.0, -1.0, 0.5), (4.0, -3.0, 2.0))

    def test_05_mat4_trs_rotation_90_deg_z(self) -> None:
        m = mat4_trs_euler(rz_deg=90.0)
        x, y, z = mat4_apply_point(m, 1.0, 0.0, 0.0)
        self.assertAlmostEqual(x, 0.0, places=5)
        self.assertAlmostEqual(y, 1.0, places=5)
        self.assertAlmostEqual(z, 0.0, places=5)

    def test_06_mat4_trs_rotation_about_pivot(self) -> None:
        m = mat4_trs_euler(rz_deg=180.0, pivot=(10.0, 10.0, 0.0))
        x, y, _ = mat4_apply_point(m, 15.0, 10.0, 0.0)
        self.assertAlmostEqual(x, 5.0, places=4)
        self.assertAlmostEqual(y, 10.0, places=4)

    def test_07_mat4_trs_pitch_x_90_deg(self) -> None:
        m = mat4_trs_euler(rx_deg=90.0)
        x, y, z = mat4_apply_point(m, 0.0, 1.0, 0.0)
        self.assertAlmostEqual(x, 0.0, places=5)
        self.assertAlmostEqual(y, 0.0, places=5)
        self.assertAlmostEqual(z, 1.0, places=5)

    def test_08_mat4_trs_yaw_y_90_deg(self) -> None:
        m = mat4_trs_euler(ry_deg=90.0)
        x, y, z = mat4_apply_point(m, 0.0, 0.0, 1.0)
        self.assertAlmostEqual(x, 1.0, places=5)
        self.assertAlmostEqual(y, 0.0, places=5)
        self.assertAlmostEqual(z, 0.0, places=5)

    def test_09_mat4_mul_associative_identity(self) -> None:
        a = mat4_trs_euler(tx=4.0, ty=-3.0, rz_deg=35.0, sx=1.5, sy=0.8)
        self.assertEqual(mat4_mul(mat4_identity(), a), a)
        self.assertEqual(mat4_mul(a, mat4_identity()), a)

    def test_10_mat4_mul_composition_order(self) -> None:
        t = mat4_trs_euler(tx=5.0, ty=0.0)
        s = mat4_trs_euler(sx=2.0, sy=2.0)
        ts = mat4_mul(t, s)
        st = mat4_mul(s, t)
        self.assertEqual(mat4_apply_point(ts, 1.0, 0.0, 0.0), (7.0, 0.0, 0.0))
        self.assertEqual(mat4_apply_point(st, 1.0, 0.0, 0.0), (12.0, 0.0, 0.0))

    def test_11_mat3_from_mat4_2d_inverse_cancels(self) -> None:
        m = mat4_trs_euler(tx=8.0, ty=-4.0, rz_deg=27.0, sx=1.4, sy=0.9, pivot=(20.0, 20.0, 0.0))
        fwd, inv = mat3_from_mat4_2d(m)
        px, py = 33.0, 17.0
        qx = fwd[0][0] * px + fwd[0][1] * py + fwd[0][2]
        qy = fwd[1][0] * px + fwd[1][1] * py + fwd[1][2]
        rx = inv[0][0] * qx + inv[0][1] * qy + inv[0][2]
        ry = inv[1][0] * qx + inv[1][1] * qy + inv[1][2]
        self.assertAlmostEqual(rx, px, places=4)
        self.assertAlmostEqual(ry, py, places=4)

    def test_12_project_point_persp_center_invariant(self) -> None:
        px, py, sc = project_point_persp(100.0, 100.0, 50.0, cam_cx=100.0, cam_cy=100.0, focal_dist=500.0)
        self.assertAlmostEqual(px, 100.0, places=5)
        self.assertAlmostEqual(py, 100.0, places=5)
        self.assertGreater(sc, 1.0)

    def test_13_project_point_persp_closer_is_larger(self) -> None:
        far_x, _, _ = project_point_persp(150.0, 100.0, 0.0, cam_cx=100.0, cam_cy=100.0, focal_dist=400.0)
        near_x, _, _ = project_point_persp(150.0, 100.0, 100.0, cam_cx=100.0, cam_cy=100.0, focal_dist=400.0)
        self.assertGreater(near_x - 100.0, far_x - 100.0)

    def test_14_is_backdrop_layer_by_id(self) -> None:
        self.assertTrue(is_backdrop_layer({"id": "sky_bg", "op": "rect", "w": 95, "h": 95}, 100, 100))

    def test_15_is_backdrop_layer_full_gradient(self) -> None:
        self.assertTrue(is_backdrop_layer({"id": "g", "op": "gradient", "w": 90, "h": 70}, 100, 100))

    def test_16_is_backdrop_layer_foreground_false(self) -> None:
        self.assertFalse(is_backdrop_layer({"id": "torso", "op": "ellipse", "cx": 50, "cy": 50, "rx": 18, "ry": 20}, 100, 100))

    def test_17_resolve_layer_role_backdrop(self) -> None:
        role = resolve_layer_role({"id": "backdrop", "op": "rect", "w": 100, "h": 100}, 100, 100)
        self.assertEqual(role.value, "backdrop")

    def test_18_resolve_layer_role_eye(self) -> None:
        role = resolve_layer_role({"id": "eye_l", "op": "ellipse", "cx": 40, "cy": 40, "rx": 8, "ry": 8}, 100, 100)
        self.assertEqual(role.value, "eye_iris")

    def test_19_resolve_layer_role_hero(self) -> None:
        role = resolve_layer_role({"id": "hero_body", "group": "cat", "op": "ellipse", "cx": 50, "cy": 60, "rx": 20, "ry": 20}, 100, 100)
        self.assertEqual(role.value, "body")

    def test_20_layer_pivot_circle_defaults(self) -> None:
        px, py, pz = layer_pivot({"op": "circle", "cx": 24, "cy": 36, "z": 5}, 100, 100)
        self.assertEqual((px, py, pz), (24.0, 36.0, 5.0))

    def test_21_layer_pivot_rect_center(self) -> None:
        px, py, _ = layer_pivot({"op": "rect", "x": 10, "y": 20, "w": 40, "h": 60}, 100, 100)
        self.assertEqual((px, py), (30.0, 50.0))

    def test_22_layer_pivot_polygon_mean(self) -> None:
        px, py, _ = layer_pivot({"op": "polygon", "points": [[0, 0], [30, 0], [0, 30]]}, 100, 100)
        self.assertAlmostEqual(px, 10.0)
        self.assertAlmostEqual(py, 10.0)

    def test_23_solve_rig_hierarchy_inherits_parent_rotation(self) -> None:
        layers = [
            {"id": "torso", "op": "circle", "cx": 50.0, "cy": 50.0, "r": 12.0, "transform": {"rotate_deg": 90.0}},
            {"id": "head", "parent": "torso", "op": "circle", "cx": 50.0, "cy": 25.0, "r": 8.0},
        ]
        solved, mats = solve_rig_hierarchy(layers, 100, 100)
        head = next(l for l in solved if l["id"] == "head")
        self.assertIn("head", mats)
        # Rotated +90 deg around (50,50): (50,25) -> offset (0,-25) -> rotated (25,0) -> (75,50)
        self.assertAlmostEqual(float(head["cx"]), 75.0, delta=0.5)
        self.assertAlmostEqual(float(head["cy"]), 50.0, delta=0.5)

    def test_24_solve_rig_hierarchy_handles_missing_parent(self) -> None:
        layers = [{"id": "orphan", "parent": "ghost", "op": "circle", "cx": 20.0, "cy": 20.0, "r": 5.0}]
        solved, _ = solve_rig_hierarchy(layers, 64, 64)
        self.assertEqual(solved[0]["cx"], 20.0)

    def test_25_solve_rig_hierarchy_handles_cycle_safely(self) -> None:
        layers = [
            {"id": "a", "parent": "b", "op": "circle", "cx": 20.0, "cy": 20.0, "r": 5.0},
            {"id": "b", "parent": "a", "op": "circle", "cx": 30.0, "cy": 30.0, "r": 5.0},
        ]
        solved, _ = solve_rig_hierarchy(layers, 64, 64)
        self.assertEqual(len(solved), 2)

    def test_26_solve_rig_hierarchy_normalized_circle(self) -> None:
        solved, _ = solve_rig_hierarchy(
            [{"op": "circle", "cx": 0.5, "cy": 0.25, "r": 0.1}], 200, 100, coord_mode="normalized"
        )
        self.assertAlmostEqual(solved[0]["cx"], 100.0)
        self.assertAlmostEqual(solved[0]["cy"], 25.0)
        self.assertAlmostEqual(solved[0]["r"], 10.0)

    def test_27_solve_rig_hierarchy_normalized_rect(self) -> None:
        solved, _ = solve_rig_hierarchy(
            [{"op": "rect", "x": 0.1, "y": 0.2, "w": 0.5, "h": 0.4}], 100, 200, coord_mode="normalized"
        )
        self.assertAlmostEqual(solved[0]["x"], 10.0)
        self.assertAlmostEqual(solved[0]["y"], 40.0)
        self.assertAlmostEqual(solved[0]["w"], 50.0)
        self.assertAlmostEqual(solved[0]["h"], 80.0)

    def test_28_solve_rig_hierarchy_normalized_polygon(self) -> None:
        solved, _ = solve_rig_hierarchy(
            [{"op": "polygon", "points": [[0.2, 0.3], [0.8, 0.3], [0.5, 0.9]]}], 100, 100, coord_mode="normalized"
        )
        self.assertEqual(solved[0]["points"], [[20.0, 30.0], [80.0, 30.0], [50.0, 90.0]])

    def test_29_expand_layer_for_stage1_lathe_converts_to_polygon_or_rect(self) -> None:
        out = expand_layer_for_stage1({"op": "lathe", "cx": 50, "cy": 50, "h": 40, "radii": [10, 15, 12]}, 100, 100)
        self.assertIn(out["op"], ("polygon", "ellipse", "lathe"))

    def test_30_expand_layer_for_stage1_blob_preserves_shape_info(self) -> None:
        out = expand_layer_for_stage1({"op": "blob", "cx": 50, "cy": 50, "rx": 18, "ry": 12}, 100, 100)
        self.assertIn("cx", out)


class TestSDFPrimitivesAndCSG(unittest.TestCase):
    def test_31_sdf_circle_center_negative_outside_positive(self) -> None:
        xx, yy = _xy(48, 48)
        d, z, grp, col, mat = sdf_primitive_2d_np(xx, yy, {"op": "circle", "cx": 24, "cy": 24, "r": 10, "fill": "#ff0000"}, 48, 48)
        self.assertLess(float(d[24, 24]), -8.0)
        self.assertGreater(float(d[0, 0]), 10.0)
        self.assertGreater(float(z[24, 24]), 0.0)
        self.assertIsNone(grp)
        self.assertAlmostEqual(col[0], 1.0, places=2)
        self.assertEqual(mat.kind, "matte")

    def test_32_sdf_ellipse_aspect_ratio(self) -> None:
        xx, yy = _xy(48, 48)
        d, _, _, _, _ = sdf_primitive_2d_np(xx, yy, {"op": "ellipse", "cx": 24, "cy": 24, "rx": 14, "ry": 6, "fill": "#00ff00"}, 48, 48)
        self.assertLess(float(d[24, 34]), 0.0)
        self.assertGreater(float(d[34, 24]), 0.0)

    def test_33_sdf_rect_exact_bounds(self) -> None:
        xx, yy = _xy(48, 48)
        d, _, _, _, _ = sdf_primitive_2d_np(xx, yy, {"op": "rect", "x": 14, "y": 14, "w": 20, "h": 20, "fill": "#ffffff"}, 48, 48)
        self.assertLess(float(d[24, 24]), -8.0)
        self.assertGreater(float(d[5, 5]), 5.0)

    def test_34_sdf_rounded_rect_rounds_corners(self) -> None:
        xx, yy = _xy(48, 48)
        d_sq, _, _, _, _ = sdf_primitive_2d_np(xx, yy, {"op": "rect", "x": 14, "y": 14, "w": 20, "h": 20, "fill": "#fff"}, 48, 48)
        d_rd, _, _, _, _ = sdf_primitive_2d_np(xx, yy, {"op": "rounded_rect", "x": 14, "y": 14, "w": 20, "h": 20, "radius": 6, "fill": "#fff"}, 48, 48)
        # Near corner (14, 14), rounded rect has larger positive distance than sharp square
        self.assertGreater(float(d_rd[14, 14]), float(d_sq[14, 14]))

    def test_35_sdf_polygon_triangle(self) -> None:
        xx, yy = _xy(48, 48)
        d, _, _, _, _ = sdf_primitive_2d_np(xx, yy, {"op": "polygon", "points": [[24, 8], [8, 40], [40, 40]], "fill": "#fff"}, 48, 48)
        self.assertLess(float(d[30, 24]), 0.0)
        self.assertGreater(float(d[4, 4]), 0.0)

    def test_36_sdf_star_polygon(self) -> None:
        xx, yy = _xy(48, 48)
        d, _, _, _, _ = sdf_primitive_2d_np(xx, yy, {"op": "star", "cx": 24, "cy": 24, "outer_r": 16, "inner_r": 7, "points": 5, "fill": "#ffd700"}, 48, 48)
        self.assertLess(float(d[24, 24]), -4.0)
        self.assertGreater(float(d[2, 2]), 5.0)

    def test_37_sdf_line_capsule(self) -> None:
        xx, yy = _xy(48, 48)
        d, _, _, _, _ = sdf_primitive_2d_np(xx, yy, {"op": "line", "x1": 10, "y1": 24, "x2": 38, "y2": 24, "width": 6, "fill": "#fff"}, 48, 48)
        self.assertLess(float(d[24, 24]), -2.0)
        self.assertGreater(float(d[10, 24]), 5.0)

    def test_38_sdf_bezier_curve(self) -> None:
        xx, yy = _xy(48, 48)
        d, _, _, _, _ = sdf_primitive_2d_np(xx, yy, {"op": "bezier", "p0": [8, 36], "p1": [18, 12], "p2": [30, 12], "p3": [40, 36], "width": 6, "fill": "#fff"}, 48, 48)
        self.assertLess(float(d.min()), 0.0)

    def test_39_sdf_lathe_tapered_vessel(self) -> None:
        xx, yy = _xy(48, 48)
        d, z, _, _, _ = sdf_primitive_2d_np(xx, yy, {"op": "lathe", "cx": 24, "cy": 24, "h": 28, "radii": [6, 12, 8], "fill": "#fff"}, 48, 48)
        self.assertLess(float(d[24, 24]), 0.0)
        self.assertGreater(float(z[24, 24]), float(z[24, 14]))

    def test_40_sdf_blob_organic_noise_varies_contour(self) -> None:
        xx, yy = _xy(48, 48)
        d1, _, _, _, _ = sdf_primitive_2d_np(xx, yy, {"op": "blob", "cx": 24, "cy": 24, "rx": 14, "ry": 14, "sculpt_amp": 4.0, "seed": 1, "fill": "#fff"}, 48, 48)
        d2, _, _, _, _ = sdf_primitive_2d_np(xx, yy, {"op": "blob", "cx": 24, "cy": 24, "rx": 14, "ry": 14, "sculpt_amp": 4.0, "seed": 99, "fill": "#fff"}, 48, 48)
        self.assertGreater(float(np.abs(d1 - d2).max()), 0.2)

    def test_41_sdf_crescent_carves_inner_disc(self) -> None:
        xx, yy = _xy(48, 48)
        d, _, _, _, _ = sdf_primitive_2d_np(xx, yy, {"op": "crescent", "cx": 24, "cy": 24, "r": 14, "offset_x": 6, "fill": "#fde047"}, 48, 48)
        # Right offset center should be carved outside (>0), left sliver inside (<0)
        self.assertGreater(float(d[24, 30]), 0.0)
        self.assertLess(float(d[24, 13]), 0.0)

    def test_42_sdf_superellipse_squircle(self) -> None:
        xx, yy = _xy(48, 48)
        d, _, _, _, _ = sdf_primitive_2d_np(xx, yy, {"op": "squircle", "cx": 24, "cy": 24, "rx": 12, "ry": 12, "p": 4.0, "fill": "#fff"}, 48, 48)
        self.assertLess(float(d[24, 24]), -5.0)
        self.assertGreater(float(d[4, 4]), 5.0)

    def test_43_sdf_torus_hollow_center(self) -> None:
        xx, yy = _xy(48, 48)
        d, _, _, _, _ = sdf_primitive_2d_np(xx, yy, {"op": "torus", "cx": 24, "cy": 24, "major_r": 12, "minor_r": 4, "fill": "#fff"}, 48, 48)
        self.assertGreater(float(d[24, 24]), 4.0)
        self.assertLess(float(d[24, 36]), -2.0)

    def test_44_sdf_cone_tapers_top_to_bottom(self) -> None:
        xx, yy = _xy(48, 48)
        d, _, _, _, _ = sdf_primitive_2d_np(xx, yy, {"op": "cone", "cx": 24, "cy": 24, "h": 24, "top_r": 3, "bot_r": 14, "fill": "#fff"}, 48, 48)
        # At y=16 (near top) x=32 is outside, at y=32 (near bottom) x=32 is inside
        self.assertGreater(float(d[14, 32]), 0.0)
        self.assertLess(float(d[32, 32]), 0.0)

    def test_45_sdf_arch_doorway_opening(self) -> None:
        xx, yy = _xy(48, 48)
        d, _, _, _, _ = sdf_primitive_2d_np(xx, yy, {"op": "arch", "cx": 24, "cy": 26, "rx": 12, "h": 28, "thick": 4, "hollow": True, "fill": "#fff"}, 48, 48)
        self.assertLess(float(d[14, 24]), 0.0)
        self.assertGreater(float(d[36, 24]), 0.0)

    def test_46_sdf_unknown_op_returns_none(self) -> None:
        xx, yy = _xy(32, 32)
        d, z, _, _, _ = sdf_primitive_2d_np(xx, yy, {"op": "nonexistent_shape", "fill": "#fff"}, 32, 32)
        self.assertIsNone(d)
        self.assertIsNone(z)

    def test_47_sdf_transparent_fill_skipped(self) -> None:
        xx, yy = _xy(32, 32)
        d, _, _, col, _ = sdf_primitive_2d_np(xx, yy, {"op": "circle", "cx": 16, "cy": 16, "r": 8, "fill": "#ffffff00"}, 32, 32)
        self.assertIsNone(d)
        self.assertAlmostEqual(col[3], 0.0, places=3)

    def test_48_sdf_skips_backdrop_by_default_and_allows_when_flag_set(self) -> None:
        xx, yy = _xy(32, 32)
        layer = {"id": "bg", "op": "rect", "x": 0, "y": 0, "w": 32, "h": 32, "fill": "#123456"}
        d_skip, _, _, _, _ = sdf_primitive_2d_np(xx, yy, layer, 32, 32, include_backdrops=False)
        d_inc, _, _, _, _ = sdf_primitive_2d_np(xx, yy, layer, 32, 32, include_backdrops=True)
        self.assertIsNone(d_skip)
        self.assertIsNotNone(d_inc)

    def test_49_sdf_transform_rotate_shifts_ellipse_major_axis(self) -> None:
        xx, yy = _xy(48, 48)
        d, _, _, _, _ = sdf_primitive_2d_np(xx, yy, {"op": "ellipse", "cx": 24, "cy": 24, "rx": 14, "ry": 5, "transform": {"rotate_deg": 90.0}, "fill": "#fff"}, 48, 48)
        # After 90 deg rotation, major axis is vertical
        self.assertLess(float(d[34, 24]), 0.0)
        self.assertGreater(float(d[24, 34]), 0.0)

    def test_50_sdf_group_defaults_to_fur_material(self) -> None:
        xx, yy = _xy(32, 32)
        _, _, grp, _, mat = sdf_primitive_2d_np(xx, yy, {"op": "circle", "cx": 16, "cy": 16, "r": 8, "group": "owl", "fill": "#fff"}, 32, 32)
        self.assertEqual(grp, "owl")
        self.assertEqual(mat.kind, "fur")

    def test_51_csg_subtract_hard_carves_hole(self) -> None:
        xx, yy = _xy(48, 48)
        d_outer = np.hypot(xx - 24, yy - 24) - 16.0
        d_inner = np.hypot(xx - 24, yy - 24) - 6.0
        d = csg_subtract(d_outer, d_inner, k=0.0)
        self.assertGreater(float(d[24, 24]), 4.0)
        self.assertLess(float(d[24, 34]), -2.0)

    def test_52_csg_subtract_smooth_softens_seam(self) -> None:
        xx, yy = _xy(48, 48)
        d_a = np.hypot(xx - 20, yy - 24) - 12.0
        d_b = np.hypot(xx - 28, yy - 24) - 10.0
        hard = csg_subtract(d_a, d_b, k=0.0)
        smooth = csg_subtract(d_a, d_b, k=6.0)
        self.assertTrue(np.all(smooth >= hard - 1e-4))

    def test_53_csg_intersect_only_overlap_inside(self) -> None:
        xx, yy = _xy(48, 48)
        d_a = np.hypot(xx - 18, yy - 24) - 10.0
        d_b = np.hypot(xx - 30, yy - 24) - 10.0
        d = csg_intersect(d_a, d_b, k=0.0)
        self.assertLess(float(d[24, 24]), 0.0)
        self.assertGreater(float(d[24, 12]), 0.0)

    def test_54_csg_intersect_smooth_rounds_corner(self) -> None:
        xx, yy = _xy(48, 48)
        d_a = np.hypot(xx - 18, yy - 24) - 10.0
        d_b = np.hypot(xx - 30, yy - 24) - 10.0
        hard = csg_intersect(d_a, d_b, k=0.0)
        smooth = csg_intersect(d_a, d_b, k=4.0)
        self.assertTrue(np.any(smooth > hard))

    def test_55_sdf_lathe_profile_np_dimensions(self) -> None:
        xx, yy = _xy(32, 32)
        d, r_ref, max_h = sdf_lathe_profile_np(xx, yy, cx=16.0, cy=16.0, h_box=20.0, radii=[5, 10, 4], w=32, h=32)
        self.assertEqual(d.shape, (32, 32))
        self.assertEqual(r_ref, 10.0)
        self.assertLess(max_h, 10.0)

    def test_56_sdf_blob_np_deterministic_by_seed(self) -> None:
        xx, yy = _xy(32, 32)
        a, _, _ = sdf_blob_np(xx, yy, cx=16, cy=16, rx=10, ry=8, w=32, h=32, seed=7)
        b, _, _ = sdf_blob_np(xx, yy, cx=16, cy=16, rx=10, ry=8, w=32, h=32, seed=7)
        np.testing.assert_allclose(a, b, atol=1e-6)

    def test_57_environment_presets_catalog_populated(self) -> None:
        for name in ("studio", "dark_luxury", "sunset", "night_neon", "winter_snow", "forest_day", "cosmos", "cyber_city"):
            self.assertIn(name, ENVIRONMENT_PRESETS)

    def test_58_build_environment_backdrop_studio(self) -> None:
        can = TensorCanvas(48, 48)
        cfg = build_environment_backdrop(can, "studio", seed=11)
        self.assertEqual(cfg["kind"], "cyclorama")
        self.assertGreater(float(can._arr[..., :3].std()), 0.01)

    def test_59_build_environment_backdrop_sunset_warm(self) -> None:
        can = TensorCanvas(48, 48)
        build_environment_backdrop(can, "sunset", seed=3)
        rgb = can._arr[:30, :, :3]
        self.assertGreater(float(rgb[..., 0].mean()), float(rgb[..., 2].mean()) * 0.85)

    def test_60_build_environment_backdrop_cosmos_dark_base(self) -> None:
        can = TensorCanvas(48, 48)
        build_environment_backdrop(can, "cosmos", seed=5)
        self.assertGreater(float(can._arr[..., :3].max()), 0.2)

    def test_61_build_environment_backdrop_custom_dict_overrides(self) -> None:
        can = TensorCanvas(48, 48)
        cfg = build_environment_backdrop(can, {"preset": "forest_day", "ambient": 0.55})
        self.assertEqual(cfg["ambient"], 0.55)

    def test_62_build_environment_backdrop_unknown_falls_back(self) -> None:
        can = TensorCanvas(32, 32)
        cfg = build_environment_backdrop(can, "nonexistent_preset")
        self.assertIn("ambient", cfg)

    def test_63_render_aurora_sky_np_adds_green_curtain_above_horizon(self) -> None:
        can = TensorCanvas(48, 48)
        can._arr[..., :3] = 0.0
        render_aurora_sky_np(can, seed=42, horizon_ratio=0.72)
        upper_g = float(can._arr[:30, :, 1].mean())
        lower_g = float(can._arr[40:, :, 1].mean())
        self.assertGreater(upper_g, lower_g)

    def test_64_render_galaxy_nebula_np_bright_galactic_core(self) -> None:
        can = TensorCanvas(48, 48)
        can._arr[..., :3] = 0.0
        render_galaxy_nebula_np(can, seed=42, center_xy=(0.5, 0.5))
        core_lum = float(can._arr[22:26, 22:26, :3].mean())
        corner_lum = float(can._arr[0:4, 0:4, :3].mean())
        self.assertGreater(core_lum, corner_lum)


if __name__ == "__main__":
    unittest.main()
