"""Backward-compatible facade re-exporting 4x4 hierarchy transforms and Euclidean SDF kernels."""
from .sdf import sdf_primitive_2d_np
from .transforms import (
    Mat4,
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

__all__ = [
    "Mat4",
    "is_backdrop_layer",
    "layer_pivot",
    "mat3_from_mat4_2d",
    "mat4_apply_point",
    "mat4_identity",
    "mat4_mul",
    "mat4_trs_euler",
    "project_point_persp",
    "resolve_layer_role",
    "sdf_primitive_2d_np",
    "solve_rig_hierarchy",
]
