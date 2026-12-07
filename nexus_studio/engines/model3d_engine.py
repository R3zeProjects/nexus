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


def _export_glb(
    path: Path,
    verts: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray,
    color_rgb: Tuple[float, float, float],
    metallic: float = 0.25,
    roughness: float = 0.45,
) -> None:
    """Write a valid standalone binary glTF 2.0 (.glb) file with zero external dependencies."""
    pos_bytes = verts.astype(np.float32).tobytes()
    norm_bytes = normals.astype(np.float32).tobytes()
    idx_bytes = faces.astype(np.uint32).tobytes()

    def pad4(b: bytes) -> bytes:
        rem = len(b) % 4
        return b + (b"\x00" * (4 - rem) if rem else b"")

    pos_p = pad4(pos_bytes)
    norm_p = pad4(norm_bytes)
    idx_p = pad4(idx_bytes)
    bin_blob = pos_p + norm_p + idx_p

    vmin = verts.min(axis=0).tolist()
    vmax = verts.max(axis=0).tolist()

    gltf = {
        "asset": {"version": "2.0", "generator": "Nexus Code 3D Studio"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "NexusMesh"}],
        "materials": [
            {
                "name": "NexusPBR",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [color_rgb[0], color_rgb[1], color_rgb[2], 1.0],
                    "metallicFactor": float(metallic),
                    "roughnessFactor": float(roughness),
                },
            }
        ],
        "meshes": [
            {
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "NORMAL": 1},
                        "indices": 2,
                        "material": 0,
                    }
                ]
            }
        ],
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(pos_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": len(pos_p), "byteLength": len(norm_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": len(pos_p) + len(norm_p), "byteLength": len(idx_bytes), "target": 34963},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": int(len(verts)), "type": "VEC3", "min": vmin, "max": vmax},
            {"bufferView": 1, "componentType": 5126, "count": int(len(normals)), "type": "VEC3"},
            {"bufferView": 2, "componentType": 5125, "count": int(faces.size), "type": "SCALAR"},
        ],
    }

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    header = struct.pack("<III", 0x46546C67, 2, total_len)
    json_chunk = struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
    bin_chunk = struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob
    path.write_bytes(header + json_chunk + bin_chunk)


def _export_obj(path: Path, verts: np.ndarray, faces: np.ndarray) -> None:
    lines = ["# Exported by Nexus Code 3D Studio"]
    for v in verts:
        lines.append(f"v {v[0]:.5f} {v[1]:.5f} {v[2]:.5f}")
    for f in faces:
        lines.append(f"f {int(f[0])+1} {int(f[1])+1} {int(f[2])+1}")
    path.write_text("\n".join(lines), encoding="utf-8")


class Model3DStudioEngine:
    """Prompt-driven & parametric 3D mesh generator with GLB + OBJ export & live viewport JSON."""

    PRESETS = [
        "spaceship", "crystal", "castle_tower", "tree",
        "torus_knot", "terrain", "vase", "robot_head", "planet",
    ]

    def __init__(self, cfg: StudioConfig, assets: AssetStore, registry=None) -> None:
        self.cfg = cfg
        self.assets = assets
        self.registry = registry
        self._dpt_cache: Dict[str, Any] = {}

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
        preset = self._infer_preset(prompt, params.get("preset") or "auto")
        color_hex = params.get("color") or "#4f8cff"
        metallic = float(params.get("metallic", 0.35))
        roughness = float(params.get("roughness", 0.35))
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
        rgb = _hex_to_rgb(color_hex)

        glb_path = self.assets.new_path("model3d", "glb", prefix=f"m3d_{preset}")
        _export_glb(glb_path, verts, faces, normals, rgb, metallic, roughness)

        obj_path = glb_path.with_suffix(".obj")
        _export_obj(obj_path, verts, faces)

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
            device = "cuda" if torch.cuda.is_available() else "cpu"
            net = net.to(device)
            self._dpt_cache[model.path] = (proc, net, device)
        proc, net, device = self._dpt_cache[model.path]

        inputs = proc(images=img, return_tensors="pt").to(device)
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
        rgb = _hex_to_rgb(color_hex)

        glb_path = self.assets.new_path("model3d", "glb", prefix="m3d_relief")
        _export_glb(glb_path, verts_arr, faces_arr, normals, rgb, metallic, roughness)
        obj_path = glb_path.with_suffix(".obj")
        _export_obj(obj_path, verts_arr, faces_arr)

        asset = self.assets.register(
            kind="model3d",
            path=glb_path,
            title=f"3D Relief ({src_path.stem[:20]})",
            prompt=f"Image→3D via {model.name}",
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
