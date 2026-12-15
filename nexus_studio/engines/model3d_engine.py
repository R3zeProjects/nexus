"""3D Model Studio Engine — Prompt/Parametric 3D Mesh Generator + GLB/OBJ/STL Exporters."""

from __future__ import annotations

import hashlib
import json
import math
import struct
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from ..config import StudioConfig
from ..neural_bridge import accelerate_studio_model
from .asset_store import AssetStore


def _hex_to_rgb(hex_color: str) -> Tuple[float, float, float]:
    h = (hex_color or "#4f8cff").lstrip("#")
    if len(h) != 6:
        return (0.31, 0.55, 1.0)
    return (
        int(h[0:2], 16) / 255.0,
        int(h[2:4], 16) / 255.0,
        int(h[4:6], 16) / 255.0,
    )


def _compute_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    normals = np.zeros_like(verts, dtype=np.float32)
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    for k in range(3):
        np.add.at(normals, faces[:, k], fn)
    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    return normals / np.maximum(lens, 1e-8)


def _merge_meshes(parts: List[Tuple[np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
    all_v = []
    all_f = []
    offset = 0
    for v, f in parts:
        all_v.append(v.astype(np.float32))
        all_f.append(f.astype(np.uint32) + offset)
        offset += len(v)
    return np.vstack(all_v), np.vstack(all_f)


def _make_box(sx: float, sy: float, sz: float, cx=0.0, cy=0.0, cz=0.0):
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    v = np.array([
        [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
        [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
    ], dtype=np.float32) + np.array([cx, cy, cz], dtype=np.float32)
    f = np.array([
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
        [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
    ], dtype=np.uint32)
    return v, f


def _make_cylinder(r_bot: float, r_top: float, height: float, segs: int = 16, cy=0.0):
    verts = [[0.0, cy - height * 0.5, 0.0], [0.0, cy + height * 0.5, 0.0]]
    for i in range(segs):
        a = 2 * math.pi * i / segs
        verts.append([r_bot * math.cos(a), cy - height * 0.5, r_bot * math.sin(a)])
        verts.append([r_top * math.cos(a), cy + height * 0.5, r_top * math.sin(a)])
    faces = []
    for i in range(segs):
        b0 = 2 + 2 * i
        t0 = b0 + 1
        b1 = 2 + 2 * ((i + 1) % segs)
        t1 = b1 + 1
        faces.append([0, b1, b0])
        faces.append([1, t0, t1])
        faces.append([b0, b1, t1])
        faces.append([b0, t1, t0])
    return np.array(verts, dtype=np.float32), np.array(faces, dtype=np.uint32)


def _make_sphere(radius: float = 1.0, lat: int = 18, lon: int = 28):
    verts = []
    for i in range(lat + 1):
        theta = math.pi * i / lat
        for j in range(lon):
            phi = 2 * math.pi * j / lon
            x = radius * math.sin(theta) * math.cos(phi)
            y = radius * math.cos(theta)
            z = radius * math.sin(theta) * math.sin(phi)
            verts.append([x, y, z])
    faces = []
    for i in range(lat):
        for j in range(lon):
            jn = (j + 1) % lon
            a = i * lon + j
            b = (i + 1) * lon + j
            c = (i + 1) * lon + jn
            d = i * lon + jn
            faces.append([a, b, c])
            faces.append([a, c, d])
    return np.array(verts, dtype=np.float32), np.array(faces, dtype=np.uint32)


def _make_torus_knot(p: int = 2, q: int = 3, r_major: float = 0.8, r_tube: float = 0.22, u_seg: int = 110, v_seg: int = 16):
    verts = []
    for i in range(u_seg):
        u = 2 * math.pi * i / u_seg
        r = r_major * (0.65 + 0.35 * math.cos(q * u))
        cx = r * math.cos(p * u)
        cy = r_major * 0.45 * math.sin(q * u)
        cz = r * math.sin(p * u)
        # Approximate tangent
        du = 0.01
        r2 = r_major * (0.65 + 0.35 * math.cos(q * (u + du)))
        tx = r2 * math.cos(p * (u + du)) - cx
        ty = r_major * 0.45 * math.sin(q * (u + du)) - cy
        tz = r2 * math.sin(p * (u + du)) - cz
        T = np.array([tx, ty, tz], dtype=np.float32)
        T /= max(np.linalg.norm(T), 1e-6)
        up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        if abs(np.dot(T, up)) > 0.95:
            up = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        N = np.cross(T, up)
        N /= max(np.linalg.norm(N), 1e-6)
        B = np.cross(T, N)
        for j in range(v_seg):
            v = 2 * math.pi * j / v_seg
            pt = np.array([cx, cy, cz], dtype=np.float32) + r_tube * (math.cos(v) * N + math.sin(v) * B)
            verts.append(pt.tolist())
    faces = []
    for i in range(u_seg):
        inext = (i + 1) % u_seg
        for j in range(v_seg):
            jnext = (j + 1) % v_seg
            a = i * v_seg + j
            b = inext * v_seg + j
            c = inext * v_seg + jnext
            d = i * v_seg + jnext
            faces.append([a, b, c])
            faces.append([a, c, d])
    return np.array(verts, dtype=np.float32), np.array(faces, dtype=np.uint32)


def _compute_uvs(verts: np.ndarray, normals: np.ndarray, mode: str = "box") -> np.ndarray:
    """Compute per-vertex UVs in [0, 1]^2 using smooth normal-weighted triplanar, spherical, or planar projection."""
    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    span = np.maximum(vmax - vmin, 1e-6)
    norm_v = (verts - vmin) / span
    if mode == "planar":
        return np.stack([norm_v[:, 0], 1.0 - norm_v[:, 1]], axis=1).astype(np.float32)
    if mode == "spherical":
        c = verts - verts.mean(axis=0, keepdims=True)
        r = np.maximum(np.linalg.norm(c, axis=1), 1e-6)
        u = 0.5 + np.arctan2(c[:, 2], c[:, 0]) / (2.0 * math.pi)
        v = 0.5 - np.arcsin(np.clip(c[:, 1] / r, -1.0, 1.0)) / math.pi
        return np.stack([u, v], axis=1).astype(np.float32)
    # Smooth power-4 normal-weighted triplanar UV blend (eliminates 90-degree hard box seam jumps)
    w = np.power(np.abs(normals), 4.0)
    w = w / np.maximum(np.sum(w, axis=1, keepdims=True), 1e-6)
    # X-plane: (z, 1-y), Y-plane: (x, z), Z-plane: (x, 1-y)
    u = w[:, 0] * norm_v[:, 2] + w[:, 1] * norm_v[:, 0] + w[:, 2] * norm_v[:, 0]
    v = w[:, 0] * (1.0 - norm_v[:, 1]) + w[:, 1] * norm_v[:, 2] + w[:, 2] * (1.0 - norm_v[:, 1])
    return np.clip(np.stack([u, v], axis=1), 0.0, 1.0).astype(np.float32)


def _laplacian_step(v: np.ndarray, faces: np.ndarray, weight: float) -> np.ndarray:
    n = len(v)
    acc = np.zeros_like(v)
    cnt = np.zeros((n, 1), dtype=np.float32)
    for a, b in ((0, 1), (1, 2), (2, 0)):
        np.add.at(acc, faces[:, a], v[faces[:, b]])
        np.add.at(acc, faces[:, b], v[faces[:, a]])
        np.add.at(cnt, faces[:, a], 1.0)
        np.add.at(cnt, faces[:, b], 1.0)
    avg = acc / np.maximum(cnt, 1.0)
    return v + float(weight) * (avg - v)


def _laplacian_smooth(verts: np.ndarray, faces: np.ndarray, iters: int = 2, lam: float = 0.35) -> np.ndarray:
    v = verts.astype(np.float32).copy()
    if len(v) == 0 or len(faces) == 0:
        return v
    for _ in range(max(0, iters)):
        v = _laplacian_step(v, faces, lam)
    return v


def _taubin_smooth(
    verts: np.ndarray, faces: np.ndarray, iters: int = 3, lam: float = 0.50, mu: float = -0.53
) -> np.ndarray:
    """Volume-preserving Taubin lambda/mu surface fairing — removes staircase noise without mesh shrinkage."""
    v = verts.astype(np.float32).copy()
    if len(v) == 0 or len(faces) == 0:
        return v
    for _ in range(max(0, iters)):
        v = _laplacian_step(v, faces, lam)
        v = _laplacian_step(v, faces, mu)
    return v


def _subdivide_mesh(verts: np.ndarray, faces: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Midpoint 1->4 triangle subdivision."""
    v_list = verts.tolist()
    edge_mid: Dict[Tuple[int, int], int] = {}

    def mid(i: int, j: int) -> int:
        key = (i, j) if i < j else (j, i)
        if key not in edge_mid:
            vi, vj = v_list[i], v_list[j]
            edge_mid[key] = len(v_list)
            v_list.append([(vi[0] + vj[0]) * 0.5, (vi[1] + vj[1]) * 0.5, (vi[2] + vj[2]) * 0.5])
        return edge_mid[key]

    new_f = []
    for a, b, c in faces.tolist():
        ab = mid(a, b)
        bc = mid(b, c)
        ca = mid(c, a)
        new_f.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]])
    return np.array(v_list, dtype=np.float32), np.array(new_f, dtype=np.uint32)


def _voxel_remesh(verts: np.ndarray, faces: np.ndarray, voxel_size: float) -> Tuple[np.ndarray, np.ndarray]:
    """Uniform 3D grid vertex-clustering remesh (retopology / decimation)."""
    vs = max(0.02, float(voxel_size))
    keys = np.floor(verts / vs).astype(np.int32)
    uniq_keys, inv = np.unique(keys, axis=0, return_inverse=True)
    new_v = np.zeros((len(uniq_keys), 3), dtype=np.float32)
    counts = np.zeros((len(uniq_keys), 1), dtype=np.float32)
    np.add.at(new_v, inv, verts)
    np.add.at(counts, inv, 1.0)
    new_v /= np.maximum(counts, 1.0)

    nf = inv[faces]
    valid = (nf[:, 0] != nf[:, 1]) & (nf[:, 1] != nf[:, 2]) & (nf[:, 2] != nf[:, 0])
    nf = nf[valid]
    if len(nf) == 0:
        return verts, faces
    return new_v.astype(np.float32), nf.astype(np.uint32)


def _export_glb(
    path: Path,
    verts: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray,
    color_rgb: Tuple[float, float, float],
    metallic: float = 0.25,
    roughness: float = 0.45,
    uvs: np.ndarray | None = None,
    texture_png: bytes | None = None,
) -> None:
    """Write a valid standalone binary glTF 2.0 (.glb) file with optional UVs and embedded PNG texture."""
    pos_bytes = verts.astype(np.float32).tobytes()
    norm_bytes = normals.astype(np.float32).tobytes()
    idx_bytes = faces.astype(np.uint32).tobytes()

    def pad4(b: bytes) -> bytes:
        rem = len(b) % 4
        return b + (b"\x00" * (4 - rem) if rem else b"")

    chunks: List[bytes] = [pad4(pos_bytes), pad4(norm_bytes), pad4(idx_bytes)]
    offsets = [0, len(chunks[0]), len(chunks[0]) + len(chunks[1])]
    buffer_views = [
        {"buffer": 0, "byteOffset": offsets[0], "byteLength": len(pos_bytes), "target": 34962},
        {"buffer": 0, "byteOffset": offsets[1], "byteLength": len(norm_bytes), "target": 34962},
        {"buffer": 0, "byteOffset": offsets[2], "byteLength": len(idx_bytes), "target": 34963},
    ]
    vmin = verts.min(axis=0).tolist()
    vmax = verts.max(axis=0).tolist()
    accessors = [
        {"bufferView": 0, "componentType": 5126, "count": int(len(verts)), "type": "VEC3", "min": vmin, "max": vmax},
        {"bufferView": 1, "componentType": 5126, "count": int(len(normals)), "type": "VEC3"},
        {"bufferView": 2, "componentType": 5125, "count": int(faces.size), "type": "SCALAR"},
    ]
    attrs: Dict[str, int] = {"POSITION": 0, "NORMAL": 1}

    if uvs is not None and len(uvs) == len(verts):
        uv_bytes = uvs.astype(np.float32).tobytes()
        uv_off = sum(len(c) for c in chunks)
        chunks.append(pad4(uv_bytes))
        uv_bv = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": uv_off, "byteLength": len(uv_bytes), "target": 34962})
        attrs["TEXCOORD_0"] = len(accessors)
        accessors.append({"bufferView": uv_bv, "componentType": 5126, "count": int(len(uvs)), "type": "VEC2"})

    pbr: Dict[str, Any] = {
        "baseColorFactor": [color_rgb[0], color_rgb[1], color_rgb[2], 1.0],
        "metallicFactor": float(metallic),
        "roughnessFactor": float(roughness),
    }
    images_arr: List[Dict[str, Any]] = []
    textures_arr: List[Dict[str, Any]] = []
    if texture_png:
        tex_off = sum(len(c) for c in chunks)
        chunks.append(pad4(texture_png))
        tex_bv = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": tex_off, "byteLength": len(texture_png)})
        images_arr.append({"bufferView": tex_bv, "mimeType": "image/png"})
        textures_arr.append({"source": 0})
        pbr["baseColorFactor"] = [1.0, 1.0, 1.0, 1.0]
        pbr["baseColorTexture"] = {"index": 0}

    bin_blob = b"".join(chunks)
    gltf: Dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "Nexus Code 3D Studio"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "NexusMesh"}],
        "materials": [{"name": "NexusPBR", "pbrMetallicRoughness": pbr}],
        "meshes": [{"primitives": [{"attributes": attrs, "indices": 2, "material": 0}]}],
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
    }
    if images_arr:
        gltf["images"] = images_arr
        gltf["textures"] = textures_arr

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    header = struct.pack("<III", 0x46546C67, 2, total_len)
    json_chunk = struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
    bin_chunk = struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob
    path.write_bytes(header + json_chunk + bin_chunk)


def _export_obj(path: Path, verts: np.ndarray, faces: np.ndarray) -> None:
    v_lines = [f"v {x:.5f} {y:.5f} {z:.5f}" for x, y, z in verts.tolist()]
    f_lines = [f"f {a+1} {b+1} {c+1}" for a, b, c in faces.tolist()]
    path.write_text("# Exported by Nexus Code 3D Studio\n" + "\n".join(v_lines + f_lines), encoding="utf-8")


def _require_export_pair(glb_path: Path, obj_path: Path) -> None:
    """Не регистрировать сетку, если один из файлов не создан."""
    for path in (glb_path, obj_path):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"3D export missing or empty: {path.name}")


def _make_mobius(n_u: int = 96, n_v: int = 8, radius: float = 1.0, halfwidth: float = 0.3):
    """Physics R&D v2: Welded Mobius strip mesh (Euler chi = 0, 1 boundary loop, orientation conflict = True)."""
    verts = []
    for i in range(n_u):
        u = 2.0 * math.pi * i / n_u
        for j in range(n_v + 1):
            v = -halfwidth + 2.0 * halfwidth * (j / n_v)
            x = (radius + v * math.cos(u * 0.5)) * math.cos(u)
            y = v * math.sin(u * 0.5)
            z = (radius + v * math.cos(u * 0.5)) * math.sin(u)
            verts.append([x, y, z])
    cols = n_v + 1
    faces = []
    for i in range(n_u):
        inext = (i + 1) % n_u
        for j in range(n_v):
            a = i * cols + j
            b = i * cols + (j + 1)
            if inext == 0:
                # Half-twist weld: reverse row order on seam!
                c = inext * cols + (n_v - j)
                d = inext * cols + (n_v - (j + 1))
            else:
                c = inext * cols + j
                d = inext * cols + (j + 1)
            faces.append([a, d, b])
            faces.append([a, c, d])
    return np.array(verts, dtype=np.float32), np.array(faces, dtype=np.uint32)


class Model3DStudioEngine:
    """Prompt-driven & parametric 3D mesh generator with GLB + OBJ export & live viewport JSON."""

    PRESETS = [
        "spaceship", "crystal", "castle_tower", "tree",
        "torus_knot", "mobius", "terrain", "vase", "robot_head", "planet",
    ]

    TEXTURE_STYLES = ["scifi_panel", "brushed_metal", "stone", "wood", "cyber_grid", "crystal"]

    def __init__(self, cfg: StudioConfig, assets: AssetStore, registry=None) -> None:
        self.cfg = cfg
        self.assets = assets
        self.registry = registry
        self._dpt_cache: Dict[str, Any] = {}
        self._neural3d_cache: Dict[str, Any] = {}
        self._mesh_cache: Dict[str, Dict[str, Any]] = {}

    def _infer_preset(self, prompt: str, explicit: str) -> str:
        if explicit and explicit != "auto" and explicit in self.PRESETS:
            return explicit
        p = prompt.lower()
        mapping = [
            ("ship", "spaceship"), ("fighter", "spaceship"), ("space", "spaceship"),
            ("crystal", "crystal"), ("gem", "crystal"), ("diamond", "crystal"),
            ("castle", "castle_tower"), ("tower", "castle_tower"), ("fort", "castle_tower"),
            ("tree", "tree"), ("forest", "tree"), ("pine", "tree"),
            ("terrain", "terrain"), ("mountain", "terrain"), ("landscape", "terrain"),
            ("vase", "vase"), ("cup", "vase"), ("pot", "vase"),
            ("robot", "robot_head"), ("helmet", "robot_head"), ("cyber", "robot_head"),
            ("planet", "planet"), ("saturn", "planet"), ("moon", "planet"),
        ]
        for kw, preset in mapping:
            if kw in p:
                return preset
        return "torus_knot"

    def _build_geometry(self, preset: str, seed: int) -> Tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)

        if preset == "spaceship":
            hull = _make_cylinder(0.32, 0.04, 2.2, segs=12)
            # Rotate hull along Z axis
            v_h, f_h = hull
            v_h = v_h[:, [0, 2, 1]]
            wing_l = _make_box(1.9, 0.06, 0.72, 0.0, -0.02, -0.22)
            tail = _make_box(0.08, 0.55, 0.48, 0.0, 0.28, -0.78)
            canopy = _make_box(0.26, 0.18, 0.55, 0.0, 0.16, 0.12)
            thr_l = _make_cylinder(0.11, 0.13, 0.32, segs=10)
            v_tl = thr_l[0][:, [0, 2, 1]] + np.array([-0.24, -0.04, -1.05], dtype=np.float32)
            v_tr = thr_l[0][:, [0, 2, 1]] + np.array([0.24, -0.04, -1.05], dtype=np.float32)
            return _merge_meshes([(v_h, f_h), wing_l, tail, canopy, (v_tl, thr_l[1]), (v_tr, thr_l[1])])

        if preset == "crystal":
            parts = []
            for i in range(6):
                h = float(rng.uniform(1.0, 2.2)) if i > 0 else 2.3
                r = float(rng.uniform(0.16, 0.34))
                v, f = _make_cylinder(r, 0.01, h, segs=6, cy=h * 0.45)
                if i > 0:
                    ang = i * 1.15
                    tilt = float(rng.uniform(0.22, 0.58))
                    c, s = math.cos(tilt), math.sin(tilt)
                    rot_x = np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float32)
                    ca, sa = math.cos(ang), math.sin(ang)
                    rot_y = np.array([[ca, 0, sa], [0, 1, 0], [-sa, 0, ca]], dtype=np.float32)
                    v = (v @ rot_x.T) @ rot_y.T + np.array([math.cos(ang) * 0.25, -0.1, math.sin(ang) * 0.25], dtype=np.float32)
                parts.append((v, f))
            return _merge_meshes(parts)

        if preset == "castle_tower":
            parts = [
                _make_cylinder(0.75, 0.68, 1.9, segs=16, cy=0.0),
                _make_cylinder(0.84, 0.02, 0.95, segs=16, cy=1.42),
            ]
            for i in range(8):
                a = 2 * math.pi * i / 8
                parts.append(_make_box(0.22, 0.24, 0.22, 0.68 * math.cos(a), 1.02, 0.68 * math.sin(a)))
            return _merge_meshes(parts)

        if preset == "tree":
            parts = [
                _make_cylinder(0.22, 0.12, 1.0, segs=10, cy=-0.55),
                _make_cylinder(0.95, 0.08, 0.95, segs=9, cy=0.15),
                _make_cylinder(0.74, 0.06, 0.85, segs=9, cy=0.72),
                _make_cylinder(0.50, 0.01, 0.72, segs=9, cy=1.22),
            ]
            return _merge_meshes(parts)

        if preset == "mobius":
            return _make_mobius(n_u=96, n_v=8, radius=1.0, halfwidth=0.3)

        if preset == "terrain":
            grid = 28
            xs = np.linspace(-1.4, 1.4, grid)
            zs = np.linspace(-1.4, 1.4, grid)
            verts = []
            ph1, ph2 = float(rng.uniform(0, 6.28)), float(rng.uniform(0, 6.28))
            for z in zs:
                for x in xs:
                    y = (
                        0.45 * math.sin(x * 1.9 + ph1) * math.cos(z * 1.7 + ph2)
                        + 0.22 * math.sin(x * 4.1 - z * 3.3)
                        + 0.08 * math.cos(x * 7.5 + z * 6.5)
                    )
                    verts.append([x, y, z])
            faces = []
            for r in range(grid - 1):
                for c in range(grid - 1):
                    a = r * grid + c
                    b = a + 1
                    d = a + grid
                    e = d + 1
                    faces.append([a, d, b])
                    faces.append([b, d, e])
            return np.array(verts, dtype=np.float32), np.array(faces, dtype=np.uint32)

        if preset == "vase":
            rings = 24
            segs = 24
            verts = []
            for i in range(rings):
                u = i / (rings - 1)
                y = -1.0 + 2.0 * u
                r = 0.42 + 0.34 * math.sin(u * math.pi * 1.35) + 0.12 * math.cos(u * math.pi * 3.0)
                for j in range(segs):
                    a = 2 * math.pi * j / segs
                    verts.append([r * math.cos(a), y, r * math.sin(a)])
            faces = []
            for i in range(rings - 1):
                for j in range(segs):
                    jn = (j + 1) % segs
                    a = i * segs + j
                    b = (i + 1) * segs + j
                    c = (i + 1) * segs + jn
                    d = i * segs + jn
                    faces.append([a, b, c])
                    faces.append([a, c, d])
            return np.array(verts, dtype=np.float32), np.array(faces, dtype=np.uint32)

        if preset == "robot_head":
            parts = [
                _make_box(1.15, 1.05, 1.05, 0, 0, 0),
                _make_box(0.95, 0.28, 0.18, 0, 0.14, 0.52),  # visor
                _make_box(0.52, 0.12, 0.12, 0, -0.28, 0.50),  # mouth
                _make_cylinder(0.16, 0.16, 0.25, segs=12, cy=0.65),
                _make_cylinder(0.04, 0.02, 0.55, segs=8, cy=0.95),
            ]
            return _merge_meshes(parts)

        if preset == "planet":
            sp = _make_sphere(0.82, lat=16, lon=24)
            ring = _make_torus_knot(p=1, q=0, r_major=1.35, r_tube=0.06, u_seg=48, v_seg=8)
            # Tilt ring
            rv, rf = ring
            rv = rv * np.array([1.0, 0.22, 1.0], dtype=np.float32)
            c, s = math.cos(0.42), math.sin(0.42)
            rot = np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float32)
            rv = rv @ rot.T
            return _merge_meshes([sp, (rv, rf)])

        # Default sculptural torus knot
        return _make_torus_knot(p=2, q=3)

    def generate(self, params: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        prompt = (params.get("prompt") or "Sci-fi crystal sculpture").strip()
        generation_mode = (params.get("generation_mode") or "neural_3d").lower()
        color_hex = params.get("color") or "#4f8cff"
        metallic = float(params.get("metallic", 0.35))
        roughness = float(params.get("roughness", 0.35))

        # Native Neural 3D mode (DEFAULT): strictly requires a local/cloud neural 3D model!
        if generation_mode == "neural_3d":
            model = self.registry.require("3d.neural") if self.registry else None
            if model is None:
                raise RuntimeError("A native neural 3D model (OpenAI Shap-E or TripoSR) is required.")
            return self._generate_neural_3d(model, params, prompt, color_hex, metallic, roughness, t0)

        preset = self._infer_preset(prompt, params.get("preset") or "auto")
        twist = float(params.get("twist", 0.0))
        noise = float(params.get("noise", 0.0))
        scale = max(0.25, min(3.0, float(params.get("scale", 1.0))))
        seed = int.from_bytes(hashlib.sha256(f"{prompt}|{preset}".encode()).digest()[:4], "little")

        verts, faces = self._build_geometry(preset, seed)

        # Apply geometry modifiers
        if abs(twist) > 1e-3:
            angles = verts[:, 1] * twist
            ca, sa = np.cos(angles), np.sin(angles)
            nx = verts[:, 0] * ca - verts[:, 2] * sa
            nz = verts[:, 0] * sa + verts[:, 2] * ca
            verts = verts.copy()
            verts[:, 0] = nx
            verts[:, 2] = nz

        if noise > 1e-4:
            rng = np.random.default_rng(seed + 7)
            verts = verts + rng.normal(0.0, noise * 0.12, size=verts.shape).astype(np.float32)

        verts = verts * scale
        normals = _compute_normals(verts, faces)
        uvs = _compute_uvs(verts, normals, "box")
        rgb = _hex_to_rgb(color_hex)

        glb_path = self.assets.new_path("model3d", "glb", prefix=f"m3d_{preset}")
        _export_glb(glb_path, verts, faces, normals, rgb, metallic, roughness, uvs=uvs)

        obj_path = glb_path.with_suffix(".obj")
        _export_obj(obj_path, verts, faces)
        _require_export_pair(glb_path, obj_path)

        asset = self.assets.register(
            kind="model3d",
            path=glb_path,
            title=f"3D {preset.replace('_', ' ').title()}",
            prompt=prompt,
            meta={
                "preset": preset,
                "vertices": int(len(verts)),
                "triangles": int(len(faces)),
                "color": color_hex,
                "metallic": metallic,
                "roughness": roughness,
                "obj_url": f"/assets/models3d/{obj_path.name}",
                "elapsed_s": round(time.perf_counter() - t0, 2),
            },
        )
        self._mesh_cache[asset["id"]] = {
            "verts": verts, "faces": faces, "normals": normals, "uvs": uvs,
            "color": color_hex, "metallic": metallic, "roughness": roughness,
        }
        return {
            "ok": True,
            "asset": asset,
            "preview_mesh": {
                "vertices": np.round(verts, 4).tolist(),
                "faces": faces.tolist(),
                "normals": np.round(normals, 3).tolist(),
                "color": color_hex,
                "metallic": metallic,
                "roughness": roughness,
            },
        }

    def generate_from_image(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Convert an image into a 3D depth-relief mesh using a local DPT/MiDaS depth model."""
        t0 = time.perf_counter()
        model = self.registry.require("3d.from_image") if self.registry else None
        asset_id = params.get("asset_id") or ""
        src_path = self.assets.resolve_path(asset_id)
        if not src_path:
            raise FileNotFoundError("Select an image asset first for Image → 3D")

        from PIL import Image

        img = Image.open(src_path).convert("RGB")
        grid = max(24, min(96, int(params.get("resolution", 56))))
        depth_scale = float(params.get("depth_scale", 0.55))
        color_hex = params.get("color") or "#7dd3fc"
        metallic = float(params.get("metallic", 0.2))
        roughness = float(params.get("roughness", 0.5))

        if model is None:
            raise RuntimeError("Local depth model (DPT-Hybrid MiDaS) is required for Image → 3D")

        import torch
        from transformers import DPTForDepthEstimation, DPTImageProcessor

        if model.path not in self._dpt_cache:
            proc = DPTImageProcessor.from_pretrained(model.path)
            net = DPTForDepthEstimation.from_pretrained(model.path).eval()
            net, accel_info = accelerate_studio_model(
                net, self.cfg, spec=params.get("spec"), modality="3d_depth", model_id=model.name
            )
            self._dpt_cache[model.path] = (proc, net, accel_info["device"], accel_info)
        proc, net, device, accel_info = self._dpt_cache[model.path]

        inputs = proc(images=img, return_tensors="pt").to(device)
        net_dt = next(net.parameters()).dtype
        if "pixel_values" in inputs and inputs["pixel_values"].is_floating_point():
            inputs["pixel_values"] = inputs["pixel_values"].to(dtype=net_dt)
        with torch.inference_mode():
            pred = net(**inputs).predicted_depth
            pred = torch.nn.functional.interpolate(
                pred.unsqueeze(1), size=(grid, grid), mode="bicubic", align_corners=False
            ).squeeze().float().cpu().numpy()

        dmin, dmax = float(pred.min()), float(pred.max())
        depth = (pred - dmin) / max(dmax - dmin, 1e-6)

        xs = np.linspace(-1.2, 1.2, grid, dtype=np.float32)
        ys = np.linspace(1.2, -1.2, grid, dtype=np.float32)
        verts = []
        for r in range(grid):
            for c in range(grid):
                verts.append([float(xs[c]), float(ys[r]), float((depth[r, c] - 0.5) * depth_scale)])
        faces = []
        for r in range(grid - 1):
            for c in range(grid - 1):
                a = r * grid + c
                b = a + 1
                d = a + grid
                e = d + 1
                faces.append([a, d, b])
                faces.append([b, d, e])

        verts_arr = np.array(verts, dtype=np.float32)
        faces_arr = np.array(faces, dtype=np.uint32)
        normals = _compute_normals(verts_arr, faces_arr)
        uvs = _compute_uvs(verts_arr, normals, "planar")
        rgb = _hex_to_rgb(color_hex)

        glb_path = self.assets.new_path("model3d", "glb", prefix="m3d_relief")
        _export_glb(glb_path, verts_arr, faces_arr, normals, rgb, metallic, roughness, uvs=uvs)
        obj_path = glb_path.with_suffix(".obj")
        _export_obj(obj_path, verts_arr, faces_arr)

        asset = self.assets.register(
            kind="model3d",
            path=glb_path,
            title=f"3D Relief ({src_path.stem[:20]})",
            prompt=f"Image->3D via {model.name}",
            meta={
                "preset": "depth_relief",
                "source_id": asset_id,
                "depth_model": model.name,
                "vertices": int(len(verts_arr)),
                "triangles": int(len(faces_arr)),
                "color": color_hex,
                "obj_url": f"/assets/models3d/{obj_path.name}",
                "elapsed_s": round(time.perf_counter() - t0, 2),
            },
        )
        self._mesh_cache[asset["id"]] = {
            "verts": verts_arr, "faces": faces_arr, "normals": normals, "uvs": uvs,
            "color": color_hex, "metallic": metallic, "roughness": roughness,
        }
        return {
            "ok": True,
            "asset": asset,
            "preview_mesh": {
                "vertices": np.round(verts_arr, 4).tolist(),
                "faces": faces_arr.tolist(),
                "normals": np.round(normals, 3).tolist(),
                "color": color_hex,
                "metallic": metallic,
                "roughness": roughness,
            },
        }

    # --- Mesh Cache Loader (supports .obj fallback across restarts) -----------

    def _load_mesh(self, asset_id: str) -> Dict[str, Any]:
        if asset_id in self._mesh_cache:
            return self._mesh_cache[asset_id]
        glb = self.assets.resolve_path(asset_id)
        if glb is None:
            raise FileNotFoundError("3D mesh asset not found")
        obj = glb.with_suffix(".obj")
        if not obj.exists():
            raise FileNotFoundError("Companion OBJ mesh not found for processing")
        vs, fs = [], []
        for line in obj.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("v "):
                parts = line.split()
                vs.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith("f "):
                parts = line.split()[1:4]
                fs.append([int(p.split("/")[0]) - 1 for p in parts])
        verts = np.array(vs, dtype=np.float32)
        faces = np.array(fs, dtype=np.uint32)
        normals = _compute_normals(verts, faces)
        uvs = _compute_uvs(verts, normals, "box")
        item = self.assets.get(asset_id) or {}
        meta = item.get("meta") or {}
        entry = {
            "verts": verts, "faces": faces, "normals": normals, "uvs": uvs,
            "color": meta.get("color", "#38bdf8"),
            "metallic": float(meta.get("metallic", 0.35)),
            "roughness": float(meta.get("roughness", 0.35)),
        }
        self._mesh_cache[asset_id] = entry
        return entry

    # --- Remesh (Subdivide / Voxel Retopo / Smooth) ---------------------------

    def remesh(self, params: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        asset_id = params.get("asset_id") or ""
        entry = self._load_mesh(asset_id)
        mode = (params.get("mode") or "subdivide").lower()
        smooth_iters = max(0, min(10, int(params.get("smooth_iters", 2))))
        voxel_size = max(0.03, min(0.5, float(params.get("voxel_size", 0.12))))
        levels = max(1, min(2, int(params.get("levels", 1))))

        verts, faces = entry["verts"].copy(), entry["faces"].copy()
        if mode == "subdivide":
            for _ in range(levels):
                if len(faces) > 30000:
                    break
                verts, faces = _subdivide_mesh(verts, faces)
        elif mode == "voxel":
            verts, faces = _voxel_remesh(verts, faces, voxel_size)

        if smooth_iters > 0:
            smooth_method = (params.get("smooth_method") or "taubin").lower()
            if smooth_method == "laplacian":
                verts = _laplacian_smooth(verts, faces, iters=smooth_iters)
            else:
                verts = _taubin_smooth(verts, faces, iters=smooth_iters)
        # Re-center
        verts = verts - verts.mean(axis=0, keepdims=True)
        normals = _compute_normals(verts, faces)
        uvs = _compute_uvs(verts, normals, "box")
        rgb = _hex_to_rgb(entry["color"])

        glb_path = self.assets.new_path("model3d", "glb", prefix=f"remesh_{mode}")
        _export_glb(glb_path, verts, faces, normals, rgb, entry["metallic"], entry["roughness"], uvs=uvs)
        obj_path = glb_path.with_suffix(".obj")
        _export_obj(obj_path, verts, faces)

        asset = self.assets.register(
            "model3d", glb_path, title=f"Remesh ({mode})",
            meta={
                "source_id": asset_id, "operation": f"remesh:{mode}",
                "vertices": int(len(verts)), "triangles": int(len(faces)),
                "color": entry["color"], "metallic": entry["metallic"], "roughness": entry["roughness"],
                "obj_url": f"/assets/models3d/{obj_path.name}",
                "elapsed_s": round(time.perf_counter() - t0, 2),
            },
        )
        self._mesh_cache[asset["id"]] = {
            "verts": verts, "faces": faces, "normals": normals, "uvs": uvs,
            "color": entry["color"], "metallic": entry["metallic"], "roughness": entry["roughness"],
        }
        return {
            "ok": True, "asset": asset,
            "preview_mesh": {
                "vertices": np.round(verts, 4).tolist(), "faces": faces.tolist(),
                "normals": np.round(normals, 3).tolist(), "color": entry["color"],
            },
        }

    # --- UV Texturing (Procedural PBR or Image Asset Embedded into GLB) -------

    def _synthesize_texture(self, style: str, color_hex: str, size: int = 512) -> bytes:
        import io
        from PIL import Image

        r, g, b = [int(c * 255) for c in _hex_to_rgb(color_hex)]
        y = np.linspace(0, 1, size, dtype=np.float32)[:, None]
        x = np.linspace(0, 1, size, dtype=np.float32)[None, :]
        rng = np.random.default_rng(abs(hash(f"{style}|{color_hex}")) % 2**31)

        if style == "scifi_panel":
            grid = ((np.floor(x * 8) % 2) * 0.08 + (np.floor(y * 8) % 2) * 0.08)
            seams = ((np.abs((x * 8) % 1 - 0.5) > 0.47) | (np.abs((y * 8) % 1 - 0.5) > 0.47)).astype(np.float32)
            glow = ((np.abs((x * 8) % 1 - 0.5) < 0.04) & (np.abs((y * 8) % 1 - 0.5) < 0.35)).astype(np.float32)
            base = np.stack([
                r * (0.75 + grid) * (1 - 0.65 * seams) + 40 * glow,
                g * (0.75 + grid) * (1 - 0.65 * seams) + 210 * glow,
                b * (0.75 + grid) * (1 - 0.65 * seams) + 255 * glow,
            ], axis=-1)
        elif style == "brushed_metal":
            streaks = rng.normal(0, 14, size=(size, 1)).astype(np.float32) + 8 * np.sin(y * 120)
            fine = rng.normal(0, 5, size=(size, size)).astype(np.float32)
            base = np.stack([r + streaks + fine, g + streaks + fine, b + streaks + fine], axis=-1)
        elif style == "stone":
            n1 = np.sin(x * 18 + np.cos(y * 14) * 2.2) * 24 + np.cos(y * 28 - x * 12) * 18
            speck = rng.normal(0, 12, size=(size, size)).astype(np.float32)
            base = np.stack([r * 0.8 + n1 + speck, g * 0.8 + n1 + speck, b * 0.8 + n1 + speck], axis=-1)
        elif style == "wood":
            rings = np.sin((x * 14 + 0.35 * np.sin(y * 9)) * math.pi) * 28
            base = np.stack([r * 0.85 + rings, g * 0.65 + rings * 0.7, b * 0.45 + rings * 0.4], axis=-1)
        elif style == "cyber_grid":
            gx = (np.abs((x * 16) % 1 - 0.5) > 0.44).astype(np.float32)
            gy = (np.abs((y * 16) % 1 - 0.5) > 0.44).astype(np.float32)
            line = np.maximum(gx, gy)
            base = np.stack([18 + line * r, 20 + line * g, 32 + line * b], axis=-1)
        else:  # crystal
            facets = (np.sin(x * 16 + y * 12) * np.cos(x * 9 - y * 15)) * 45
            base = np.stack([r + facets, g + facets * 1.1, b + facets * 1.2], axis=-1)

        arr = np.clip(base, 0, 255).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
        return buf.getvalue()

    def apply_texture(self, params: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        asset_id = params.get("asset_id") or ""
        entry = self._load_mesh(asset_id)
        uv_mode = (params.get("uv_mode") or "box").lower()
        style = (params.get("style") or "scifi_panel").lower()
        color_hex = params.get("color") or entry["color"]
        metallic = float(params.get("metallic", entry["metallic"]))
        roughness = float(params.get("roughness", entry["roughness"]))
        image_asset_id = params.get("image_asset_id") or ""

        verts, faces, normals = entry["verts"], entry["faces"], entry["normals"]
        uvs = _compute_uvs(verts, normals, uv_mode)

        if image_asset_id:
            img_p = self.assets.resolve_path(image_asset_id)
            if not img_p:
                raise FileNotFoundError("Selected texture image not found")
            from PIL import Image
            import io

            buf = io.BytesIO()
            Image.open(img_p).convert("RGB").resize((512, 512)).save(buf, format="PNG")
            tex_bytes = buf.getvalue()
            tex_label = img_p.stem
        else:
            tex_bytes = self._synthesize_texture(style, color_hex, 512)
            tex_label = style

        # Save standalone albedo PNG asset too
        tex_path = self.assets.new_path("image", "png", prefix=f"tex_{tex_label[:16]}")
        tex_path.write_bytes(tex_bytes)
        tex_asset = self.assets.register(
            "image", tex_path, title=f"Albedo Texture ({tex_label})",
            meta={"source_3d_id": asset_id, "uv_mode": uv_mode, "style": tex_label},
        )

        glb_path = self.assets.new_path("model3d", "glb", prefix=f"textured_{tex_label[:12]}")
        _export_glb(glb_path, verts, faces, normals, _hex_to_rgb(color_hex), metallic, roughness, uvs=uvs, texture_png=tex_bytes)
        obj_path = glb_path.with_suffix(".obj")
        _export_obj(obj_path, verts, faces)

        asset = self.assets.register(
            "model3d", glb_path, title=f"Textured 3D ({tex_label})",
            meta={
                "source_id": asset_id, "operation": "texture", "uv_mode": uv_mode,
                "texture_url": tex_asset["url"], "texture_id": tex_asset["id"],
                "vertices": int(len(verts)), "triangles": int(len(faces)),
                "color": color_hex, "metallic": metallic, "roughness": roughness,
                "obj_url": f"/assets/models3d/{obj_path.name}",
                "elapsed_s": round(time.perf_counter() - t0, 2),
            },
        )
        self._mesh_cache[asset["id"]] = {
            "verts": verts, "faces": faces, "normals": normals, "uvs": uvs,
            "color": color_hex, "metallic": metallic, "roughness": roughness,
        }
        return {
            "ok": True, "asset": asset, "texture_asset": tex_asset,
            "preview_mesh": {
                "vertices": np.round(verts, 4).tolist(), "faces": faces.tolist(),
                "normals": np.round(normals, 3).tolist(), "color": color_hex,
            },
        }

    # --- PBR Map Baking (Normal, AO, Height/Curvature, Roughness) -------------

    def bake_maps(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Bake Normal, Ambient Occlusion (AO), Height/Curvature, and Roughness maps in UV space."""
        from PIL import Image, ImageFilter

        t0 = time.perf_counter()
        asset_id = params.get("asset_id") or ""
        entry = self._load_mesh(asset_id)
        size = max(128, min(1024, int(params.get("resolution", 512))))
        uv_mode = (params.get("uv_mode") or "box").lower()

        verts, faces, normals = entry["verts"], entry["faces"], entry["normals"]
        uvs = _compute_uvs(verts, normals, uv_mode)

        # Compute per-vertex AO & Curvature proxy from local Laplacian displacement
        smooth_v = _laplacian_smooth(verts, faces, iters=3, lam=0.45)
        disp = verts - smooth_v
        curv = np.sum(disp * normals, axis=1)  # positive = convex ridge, negative = concave crevice
        c_span = max(float(np.percentile(np.abs(curv), 95)), 1e-4)
        curv_norm = np.clip(0.5 + 0.5 * (curv / c_span), 0.0, 1.0)
        ao_val = np.clip(0.55 + 0.45 * (curv / c_span) + 0.15 * normals[:, 1], 0.08, 1.0)

        # Radial height
        radii = np.linalg.norm(verts - verts.mean(axis=0, keepdims=True), axis=1)
        r_min, r_max = float(radii.min()), float(radii.max())
        height_val = (radii - r_min) / max(r_max - r_min, 1e-6)

        # Rasterize triangle vertices + centroids onto UV grid with soft splat + dilation
        norm_img = np.zeros((size, size, 3), dtype=np.float32)
        norm_img[:, :, 2] = 1.0  # neutral normal (0.5, 0.5, 1.0) -> tangent blue
        ao_img = np.full((size, size), 0.85, dtype=np.float32)
        h_img = np.full((size, size), 0.5, dtype=np.float32)
        rough_img = np.full((size, size), float(entry["roughness"]), dtype=np.float32)

        # Sample triangle barycentric points (7 samples per triangle)
        bary = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0.5, 0.5, 0), (0, 0.5, 0.5), (0.5, 0, 0.5), (1/3, 1/3, 1/3)]
        u0, u1, u2 = uvs[faces[:, 0]], uvs[faces[:, 1]], uvs[faces[:, 2]]
        n0, n1, n2 = normals[faces[:, 0]], normals[faces[:, 1]], normals[faces[:, 2]]
        a0, a1, a2 = ao_val[faces[:, 0]], ao_val[faces[:, 1]], ao_val[faces[:, 2]]
        h0, h1, h2 = height_val[faces[:, 0]], height_val[faces[:, 1]], height_val[faces[:, 2]]
        c0, c1, c2 = curv_norm[faces[:, 0]], curv_norm[faces[:, 1]], curv_norm[faces[:, 2]]

        for w0, w1, w2 in bary:
            uv_s = w0 * u0 + w1 * u1 + w2 * u2
            px = np.clip((uv_s[:, 0] * (size - 1)).astype(np.int32), 0, size - 1)
            py = np.clip((uv_s[:, 1] * (size - 1)).astype(np.int32), 0, size - 1)
            ns = w0 * n0 + w1 * n1 + w2 * n2
            ns = ns / np.maximum(np.linalg.norm(ns, axis=1, keepdims=True), 1e-6)
            norm_img[py, px] = ns * 0.5 + 0.5
            ao_s = w0 * a0 + w1 * a1 + w2 * a2
            ao_img[py, px] = ao_s
            h_img[py, px] = w0 * h0 + w1 * h1 + w2 * h2
            rough_img[py, px] = np.clip(float(entry["roughness"]) + (1.0 - ao_s) * 0.35 - (w0 * c0 + w1 * c1 + w2 * c2 - 0.5) * 0.2, 0.05, 0.98)

        maps_out: Dict[str, Any] = {}
        specs = [
            ("normal", "Normal Map", np.clip(norm_img * 255, 0, 255).astype(np.uint8), "RGB"),
            ("ao", "Ambient Occlusion (AO)", np.clip(ao_img * 255, 0, 255).astype(np.uint8), "L"),
            ("height", "Height / Displacement", np.clip(h_img * 255, 0, 255).astype(np.uint8), "L"),
            ("roughness", "Roughness Map", np.clip(rough_img * 255, 0, 255).astype(np.uint8), "L"),
        ]
        for key, label, arr, imode in specs:
            im = Image.fromarray(arr, mode=imode).filter(ImageFilter.GaussianBlur(radius=1.2))
            p = self.assets.new_path("image", "png", prefix=f"bake_{key}")
            im.save(p, format="PNG")
            maps_out[key] = self.assets.register(
                "image", p, title=f"Bake: {label}",
                meta={"source_3d_id": asset_id, "bake_type": key, "resolution": size},
            )

        return {"ok": True, "maps": maps_out, "resolution": size, "elapsed_s": round(time.perf_counter() - t0, 2)}

    # --- 3D Mesh Validator & Auto-LOD Generator (Section 23) ------------------

    def validate_mesh(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Vectorized topological & geometric validator (R&D v2: Euler chi, boundary loops, orientation conflict)."""
        asset_id = params.get("asset_id") or ""
        entry = self._load_mesh(asset_id)
        verts, faces = entry["verts"], entry["faces"]

        vmin = verts.min(axis=0)
        vmax = verts.max(axis=0)
        dims = (vmax - vmin).tolist()

        # Vectorized triangle areas
        v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
        areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
        degen = int(np.sum(areas < 1e-8))

        # Vectorized undirected & directed edge topology (10-20x faster than Python dict loop!)
        e_dir = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        e_undir = np.sort(e_dir, axis=1)
        uniq_e, counts = np.unique(e_undir, axis=0, return_counts=True)
        n_edges = int(len(uniq_e))
        boundary_edges = int(np.sum(counts == 1))
        non_manifold_edges = int(np.sum(counts > 2))

        # Orientation conflict: two adjacent faces sharing an undirected edge in the SAME direction
        _, dir_counts = np.unique(e_dir, axis=0, return_counts=True)
        orientation_conflict = bool(np.any(dir_counts > 1))

        # Euler characteristic chi = V - E + F
        euler_chi = int(len(verts)) - n_edges + int(len(faces))
        watertight = boundary_edges == 0 and non_manifold_edges == 0 and degen == 0

        return {
            "ok": True,
            "asset_id": asset_id,
            "vertices": int(len(verts)),
            "edges": n_edges,
            "triangles": int(len(faces)),
            "euler_characteristic": euler_chi,
            "bounds_m": {"x": round(dims[0], 3), "y": round(dims[1], 3), "z": round(dims[2], 3)},
            "surface_area_m2": round(float(areas.sum()), 4),
            "degenerate_faces": degen,
            "boundary_edges": boundary_edges,
            "non_manifold_edges": non_manifold_edges,
            "orientation_conflict": orientation_conflict,
            "watertight": watertight,
            "has_uvs": entry.get("uvs") is not None,
        }

    def generate_lods(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Generate LOD0 (full) + LOD1 (medium) + LOD2 (low-poly) .glb assets for game engines."""
        t0 = time.perf_counter()
        asset_id = params.get("asset_id") or ""
        entry = self._load_mesh(asset_id)
        verts, faces = entry["verts"], entry["faces"]
        span = float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0)))

        lods: Dict[str, Any] = {}
        for name, frac in (("lod0", 0.0), ("lod1", 0.045), ("lod2", 0.11)):
            if frac <= 0.0:
                lv, lf = verts.copy(), faces.copy()
            else:
                lv, lf = _voxel_remesh(verts, faces, max(0.03, span * frac))
            ln = _compute_normals(lv, lf)
            lu = _compute_uvs(lv, ln, "box")
            p = self.assets.new_path("model3d", "glb", prefix=f"{name}")
            _export_glb(p, lv, lf, ln, _hex_to_rgb(entry["color"]), entry["metallic"], entry["roughness"], uvs=lu)
            obj_path = p.with_suffix(".obj")
            _export_obj(obj_path, lv, lf)
            _require_export_pair(p, obj_path)
            lods[name] = self.assets.register(
                "model3d", p, title=f"3D {name.upper()} ({len(lf)} tris)",
                parent_ids=[asset_id],
                meta={"lod": name, "vertices": int(len(lv)), "triangles": int(len(lf)), "color": entry["color"]},
            )
        return {"ok": True, "lods": lods, "elapsed_s": round(time.perf_counter() - t0, 2)}

    def _generate_neural_3d(
        self, model, params: Dict[str, Any], prompt: str, color_hex: str,
        metallic: float, roughness: float, t0: float,
    ) -> Dict[str, Any]:
        """Run a real native neural Text-to-3D mesh pipeline (OpenAI Shap-E via diffusers)."""
        import torch
        from diffusers import ShapEPipeline

        steps = max(16, min(64, int(params.get("num_inference_steps", 32))))
        guidance = float(params.get("guidance_scale", 15.0))
        frame_size = max(64, min(256, int(params.get("frame_size", 128))))
        seed = int(params.get("seed", int(time.time()) % 100000))

        spec = params.get("spec") or getattr(self.cfg, "image_spec", "ultra:hq")
        cache_key = f"{model.path}|{spec}"
        if cache_key not in self._neural3d_cache:
            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            pipe = ShapEPipeline.from_pretrained(model.path, torch_dtype=dtype)
            pipe, accel_info = accelerate_studio_model(
                pipe, self.cfg, spec=spec, modality="3d", model_id=model.name
            )
            self._neural3d_cache[cache_key] = (pipe, accel_info)
        pipe, accel_info = self._neural3d_cache[cache_key]

        gen = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu").manual_seed(seed)
        mesh_out = pipe(
            prompt,
            guidance_scale=guidance,
            num_inference_steps=steps,
            frame_size=frame_size,
            output_type="mesh",
            generator=gen,
        ).images[0]

        verts = np.asarray(mesh_out.verts.detach().cpu(), dtype=np.float32)
        faces = np.asarray(mesh_out.faces.detach().cpu(), dtype=np.uint32)
        # Volume-preserving Taubin fairing removes Marching-Cubes voxel staircasing naturally
        if int(params.get("smooth_iters", 2)) > 0:
            verts = _taubin_smooth(verts, faces, iters=int(params.get("smooth_iters", 2)))
        verts = verts - verts.mean(axis=0, keepdims=True)
        span = max(float(np.abs(verts).max()), 1e-6)
        verts = verts / span
        normals = _compute_normals(verts, faces)
        uvs = _compute_uvs(verts, normals, "box")
        rgb = _hex_to_rgb(color_hex)

        glb_path = self.assets.new_path("model3d", "glb", prefix="neural_3d")
        _export_glb(glb_path, verts, faces, normals, rgb, metallic, roughness, uvs=uvs)
        obj_path = glb_path.with_suffix(".obj")
        _export_obj(obj_path, verts, faces)

        asset = self.assets.register(
            "model3d", glb_path, title=f"3D Neural: {prompt[:28]}", prompt=prompt,
            meta={
                "generation_mode": "neural_3d", "model": model.name,
                "vertices": int(len(verts)), "triangles": int(len(faces)),
                "steps": steps, "guidance_scale": guidance, "seed": seed,
                "color": color_hex, "metallic": metallic, "roughness": roughness,
                "obj_url": f"/assets/models3d/{obj_path.name}",
                "elapsed_s": round(time.perf_counter() - t0, 2),
            },
        )
        self._mesh_cache[asset["id"]] = {
            "verts": verts, "faces": faces, "normals": normals, "uvs": uvs,
            "color": color_hex, "metallic": metallic, "roughness": roughness,
        }
        return {
            "ok": True, "asset": asset,
            "preview_mesh": {
                "vertices": np.round(verts, 4).tolist(), "faces": faces.tolist(),
                "normals": np.round(normals, 3).tolist(), "color": color_hex,
            },
        }
