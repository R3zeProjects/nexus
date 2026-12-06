"""Commercial-safe mathematical, physical, tensor-field, and stdlib encoding primitives for media synthesis."""
from __future__ import annotations

import io
import math
import struct
from typing import Any, Sequence
import wave
import zlib

try:
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None

_NAMED_COLORS: dict[str, tuple[float, float, float, float]] = {
    "white": (1.0, 1.0, 1.0, 1.0),
    "black": (0.0, 0.0, 0.0, 1.0),
    "red": (0.93, 0.22, 0.22, 1.0),
    "green": (0.13, 0.77, 0.37, 1.0),
    "blue": (0.15, 0.45, 0.95, 1.0),
    "cyan": (0.06, 0.78, 0.90, 1.0),
    "yellow": (0.98, 0.80, 0.15, 1.0),
    "orange": (0.97, 0.48, 0.10, 1.0),
    "purple": (0.62, 0.32, 0.92, 1.0),
    "pink": (0.95, 0.38, 0.65, 1.0),
    "gray": (0.50, 0.52, 0.56, 1.0),
    "grey": (0.50, 0.52, 0.56, 1.0),
    "slate": (0.06, 0.09, 0.16, 1.0),
    "transparent": (0.0, 0.0, 0.0, 0.0),
}

# Compact 5x7 MSB-first bitmap glyphs for crisp pixel text rendering without external font files.
_GLYPHS_5X7: dict[str, tuple[int, ...]] = {
    " ": (0, 0, 0, 0, 0, 0, 0),
    "A": (14, 17, 17, 31, 17, 17, 17),
    "B": (30, 17, 17, 30, 17, 17, 30),
    "C": (14, 17, 16, 16, 16, 17, 14),
    "D": (30, 17, 17, 17, 17, 17, 30),
    "E": (31, 16, 16, 30, 16, 16, 31),
    "F": (31, 16, 16, 30, 16, 16, 16),
    "G": (14, 17, 16, 23, 17, 17, 14),
    "H": (17, 17, 17, 31, 17, 17, 17),
    "I": (14, 4, 4, 4, 4, 4, 14),
    "J": (7, 2, 2, 2, 18, 18, 12),
    "K": (17, 18, 20, 24, 20, 18, 17),
    "L": (16, 16, 16, 16, 16, 16, 31),
    "M": (17, 27, 21, 21, 17, 17, 17),
    "N": (17, 25, 21, 19, 17, 17, 17),
    "O": (14, 17, 17, 17, 17, 17, 14),
    "P": (30, 17, 17, 30, 16, 16, 16),
    "Q": (14, 17, 17, 17, 21, 18, 13),
    "R": (30, 17, 17, 30, 20, 18, 17),
    "S": (15, 16, 16, 14, 1, 1, 30),
    "T": (31, 4, 4, 4, 4, 4, 4),
    "U": (17, 17, 17, 17, 17, 17, 14),
    "V": (17, 17, 17, 17, 17, 10, 4),
    "W": (17, 17, 17, 21, 21, 27, 17),
    "X": (17, 17, 10, 4, 10, 17, 17),
    "Y": (17, 17, 10, 4, 4, 4, 4),
    "Z": (31, 1, 2, 4, 8, 16, 31),
    "0": (14, 17, 19, 21, 25, 17, 14),
    "1": (4, 12, 4, 4, 4, 4, 14),
    "2": (14, 17, 1, 6, 8, 16, 31),
    "3": (30, 1, 1, 14, 1, 1, 30),
    "4": (2, 6, 10, 18, 31, 2, 2),
    "5": (31, 16, 30, 1, 1, 17, 14),
    "6": (6, 8, 16, 30, 17, 17, 14),
    "7": (31, 1, 2, 4, 8, 8, 8),
    "8": (14, 17, 17, 14, 17, 17, 14),
    "9": (14, 17, 17, 15, 1, 2, 12),
    ":": (0, 12, 12, 0, 12, 12, 0),
    "-": (0, 0, 0, 31, 0, 0, 0),
    "+": (0, 4, 4, 31, 4, 4, 0),
    ".": (0, 0, 0, 0, 0, 12, 12),
    "!": (4, 4, 4, 4, 4, 0, 4),
    "/": (1, 2, 2, 4, 8, 8, 16),
    "=": (0, 0, 31, 0, 31, 0, 0),
    "_": (0, 0, 0, 0, 0, 0, 31),
}


def clamp(val: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if val < lo else (hi if val > hi else val)


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge0 == edge1:
        return 1.0 if x >= edge1 else 0.0
    t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def parse_color(value: Any, *, default: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)) -> tuple[float, float, float, float]:
    """Parse hex (`#rrggbb` / `#rrggbbaa` / `#rgb`), named color, or RGB/RGBA tuple into `[0..1]` floats."""
    if value is None:
        return default
    if isinstance(value, (tuple, list)) and len(value) in (3, 4):
        scale = 255.0 if any(float(c) > 1.0 for c in value) else 1.0
        r = clamp(float(value[0]) / scale)
        g = clamp(float(value[1]) / scale)
        b = clamp(float(value[2]) / scale)
        a = clamp(float(value[3]) / (255.0 if float(value[3]) > 1.0 else 1.0)) if len(value) == 4 else 1.0
        return (r, g, b, a)
    if isinstance(value, str):
        s = value.strip().lower()
        if s in _NAMED_COLORS:
            return _NAMED_COLORS[s]
        if s.startswith("#"):
            hx = s[1:]
            if len(hx) == 3:
                hx = "".join(ch * 2 for ch in hx) + "ff"
            elif len(hx) == 6:
                hx += "ff"
            if len(hx) == 8:
                try:
                    return (
                        int(hx[0:2], 16) / 255.0,
                        int(hx[2:4], 16) / 255.0,
                        int(hx[4:6], 16) / 255.0,
                        int(hx[6:8], 16) / 255.0,
                    )
                except ValueError:
                    pass
    return default


def _hash2(ix: int, iy: int, seed: int = 11) -> float:
    n = (ix * 374761393 + iy * 668265263 + seed * 2147483647) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFFFF) / float(0xFFFFFF)


def value_noise2d(x: float, y: float, seed: int = 11) -> float:
    x0 = math.floor(x)
    y0 = math.floor(y)
    tx = x - x0
    ty = y - y0
    ux = tx * tx * (3.0 - 2.0 * tx)
    uy = ty * ty * (3.0 - 2.0 * ty)
    v00 = _hash2(x0, y0, seed)
    v10 = _hash2(x0 + 1, y0, seed)
    v01 = _hash2(x0, y0 + 1, seed)
    v11 = _hash2(x0 + 1, y0 + 1, seed)
    vx0 = v00 + (v10 - v00) * ux
    vx1 = v01 + (v11 - v01) * ux
    return vx0 + (vx1 - vx0) * uy


def fbm2d(x: float, y: float, *, octaves: int = 4, lacunarity: float = 2.0, gain: float = 0.5, seed: int = 11) -> float:
    """2D Fractal Brownian Motion field in `[0..1]`."""
    total = 0.0
    amp = 0.5
    norm = 0.0
    freq = 1.0
    for _ in range(max(1, octaves)):
        total += amp * value_noise2d(x * freq, y * freq, seed)
        norm += amp
        amp *= gain
        freq *= lacunarity
    return total / max(1e-9, norm)


def cubic_bezier_points(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    steps: int = 24,
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    n = max(4, steps)
    for i in range(n + 1):
        t = i / n
        mt = 1.0 - t
        x = mt**3 * p0[0] + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * p3[0]
        y = mt**3 * p0[1] + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * p3[1]
        pts.append((x, y))
    return pts


def star_polygon_points(cx: float, cy: float, outer_r: float, inner_r: float, points: int = 5, angle_deg: float = -90.0) -> list[tuple[float, float]]:
    n = max(3, int(points))
    verts: list[tuple[float, float]] = []
    base = math.radians(angle_deg)
    step = math.pi / n
    for i in range(n * 2):
        r = outer_r if i % 2 == 0 else inner_r
        ang = base + i * step
        verts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    return verts


def dist_point_to_segment(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx = x2 - x1
    dy = y2 - y1
    len2 = dx * dx + dy * dy
    if len2 <= 1e-12:
        return math.hypot(px - x1, py - y1)
    t = clamp(((px - x1) * dx + (py - y1) * dy) / len2, 0.0, 1.0)
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def polygon_signed_distance(px: float, py: float, verts: Sequence[tuple[float, float]]) -> float:
    """Negative inside polygon, positive outside (exact Euclidean edge distance + even-odd parity)."""
    n = len(verts)
    if n < 3:
        return 1e9
    min_d2 = 1e18
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = verts[i]
        xj, yj = verts[j]
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / ((yj - yi) if abs(yj - yi) > 1e-12 else 1e-12) + xi):
            inside = not inside
        d = dist_point_to_segment(px, py, xj, yj, xi, yi)
        d2 = d * d
        if d2 < min_d2:
            min_d2 = d2
        j = i
    dist = math.sqrt(min_d2)
    return -dist if inside else dist


def ease_value(t: float, kind: str = "linear") -> float:
    u = clamp(t, 0.0, 1.0)
    k = (kind or "linear").strip().lower()
    if k == "ease_in":
        return u * u * u
    if k == "ease_out":
        return 1.0 - (1.0 - u) ** 3
    if k in ("ease_in_out", "smoothstep"):
        return u * u * (3.0 - 2.0 * u)
    if k == "bounce":
        if u < 1.0 / 2.75:
            return 7.5625 * u * u
        if u < 2.0 / 2.75:
            u -= 1.5 / 2.75
            return 7.5625 * u * u + 0.75
        if u < 2.5 / 2.75:
            u -= 2.25 / 2.75
            return 7.5625 * u * u + 0.9375
        u -= 2.625 / 2.75
        return 7.5625 * u * u + 0.984375
    return u


def spring_step(x0: float, target: float, t: float, *, omega: float = 8.0, damping: float = 0.45) -> float:
    """Analytical damped harmonic oscillator solution."""
    if t <= 0.0:
        return x0
    z = clamp(damping, 0.02, 0.99)
    wd = omega * math.sqrt(max(1e-6, 1.0 - z * z))
    return target + (x0 - target) * math.exp(-z * omega * t) * math.cos(wd * t)


class TensorCanvas:
    """2D RGBA float32 tensor canvas (NumPy-accelerated when installed, pure-Python compatible)."""

    def __init__(self, width: int, height: int, *, bg: Any = "#ffffff") -> None:
        if width < 1 or height < 1 or width > 4096 or height > 4096:
            raise ValueError(f"Canvas dimensions out of bounds: {width}x{height}")
        self.width = int(width)
        self.height = int(height)
        r, g, b, a = parse_color(bg, default=(1.0, 1.0, 1.0, 1.0))
        if _np is not None:
            self._arr = _np.empty((self.height, self.width, 4), dtype=_np.float32)
            self._arr[..., 0] = r
            self._arr[..., 1] = g
            self._arr[..., 2] = b
            self._arr[..., 3] = a
            self._yy, self._xx = _np.mgrid[0:self.height, 0:self.width].astype(_np.float32)
        else:
            self._arr = [[list((r, g, b, a)) for _ in range(self.width)] for _ in range(self.height)]
            self._yy = self._xx = None

    def copy(self) -> "TensorCanvas":
        c = TensorCanvas.__new__(TensorCanvas)
        c.width = self.width
        c.height = self.height
        if _np is not None:
            c._arr = self._arr.copy()
            c._yy = self._yy
            c._xx = self._xx
        else:
            c._arr = [[list(px) for px in row] for row in self._arr]
            c._yy = c._xx = None
        return c

    def _blend_mask_np(self, mask, color: tuple[float, float, float, float]) -> None:
        alpha = _np.clip(mask, 0.0, 1.0) * color[3]
        inv = 1.0 - alpha
        for ch in range(3):
            self._arr[..., ch] = self._arr[..., ch] * inv + color[ch] * alpha
        self._arr[..., 3] = _np.clip(self._arr[..., 3] * inv + alpha, 0.0, 1.0)

    def _blend_pixel(self, x: int, y: int, cov: float, color: tuple[float, float, float, float]) -> None:
        if not (0 <= x < self.width and 0 <= y < self.height):
            return
        a = clamp(cov) * color[3]
        if a <= 1e-5:
            return
        inv = 1.0 - a
        if _np is not None:
            px = self._arr[y, x]
            px[0] = px[0] * inv + color[0] * a
            px[1] = px[1] * inv + color[1] * a
            px[2] = px[2] * inv + color[2] * a
            px[3] = clamp(float(px[3]) * inv + a)
        else:
            px = self._arr[y][x]
            px[0] = px[0] * inv + color[0] * a
            px[1] = px[1] * inv + color[1] * a
            px[2] = px[2] * inv + color[2] * a
            px[3] = clamp(px[3] * inv + a)

    def draw_sdf(
        self,
        sdf_grid,
        *,
        fill: Any = None,
        stroke: Any = None,
        stroke_width: float = 0.0,
        bbox: tuple[int, int, int, int] | None = None,
    ) -> None:
        """Rasterize any SDF scalar field with anti-aliased fill and optional outline stroke."""
        fill_c = parse_color(fill) if fill is not None else None
        stroke_c = parse_color(stroke) if stroke is not None else None
        sw = max(0.0, float(stroke_width))
        if _np is not None:
            x0, y0, x1, y1 = bbox or (0, 0, self.width, self.height)
            sub_d = sdf_grid[y0:y1, x0:x1]
            sub_arr = self._arr[y0:y1, x0:x1]
            if fill_c is not None and fill_c[3] > 0:
                cov = _np.clip(0.5 - sub_d, 0.0, 1.0)
                alpha = cov * fill_c[3]
                inv = 1.0 - alpha
                for ch in range(3):
                    sub_arr[..., ch] = sub_arr[..., ch] * inv + fill_c[ch] * alpha
                sub_arr[..., 3] = _np.clip(sub_arr[..., 3] * inv + alpha, 0.0, 1.0)
            if stroke_c is not None and sw > 0 and stroke_c[3] > 0:
                half = sw * 0.5
                s_cov = _np.clip(0.5 - (_np.abs(sub_d) - half), 0.0, 1.0)
                alpha = s_cov * stroke_c[3]
                inv = 1.0 - alpha
                for ch in range(3):
                    sub_arr[..., ch] = sub_arr[..., ch] * inv + stroke_c[ch] * alpha
                sub_arr[..., 3] = _np.clip(sub_arr[..., 3] * inv + alpha, 0.0, 1.0)
        else:
            x0, y0, x1, y1 = bbox or (0, 0, self.width, self.height)
            for y in range(y0, y1):
                for x in range(x0, x1):
                    d = sdf_grid(x + 0.5, y + 0.5)
                    if fill_c is not None:
                        self._blend_pixel(x, y, clamp(0.5 - d), fill_c)
                    if stroke_c is not None and sw > 0:
                        self._blend_pixel(x, y, clamp(0.5 - (abs(d) - sw * 0.5)), stroke_c)

    def draw_circle(self, cx: float, cy: float, r: float, *, fill: Any = None, stroke: Any = None, stroke_width: float = 0.0) -> None:
        pad = int(math.ceil(r + stroke_width + 3))
        x0 = max(0, int(math.floor(cx)) - pad)
        y0 = max(0, int(math.floor(cy)) - pad)
        x1 = min(self.width, int(math.ceil(cx)) + pad + 1)
        y1 = min(self.height, int(math.ceil(cy)) + pad + 1)
        if x1 <= x0 or y1 <= y0:
            return
        if _np is not None:
            d = _np.empty((self.height, self.width), dtype=_np.float32)
            dx = (self._xx[y0:y1, x0:x1] + 0.5) - float(cx)
            dy = (self._yy[y0:y1, x0:x1] + 0.5) - float(cy)
            d[y0:y1, x0:x1] = _np.hypot(dx, dy) - float(r)
            self.draw_sdf(d, fill=fill, stroke=stroke, stroke_width=stroke_width, bbox=(x0, y0, x1, y1))
        else:
            self.draw_sdf(lambda px, py: math.hypot(px - cx, py - cy) - r, fill=fill, stroke=stroke, stroke_width=stroke_width, bbox=(x0, y0, x1, y1))

    def draw_ellipse(self, cx: float, cy: float, rx: float, ry: float, *, fill: Any = None, stroke: Any = None, stroke_width: float = 0.0) -> None:
        rx = max(0.5, float(rx))
        ry = max(0.5, float(ry))
        pad_x = int(math.ceil(rx + stroke_width + 3))
        pad_y = int(math.ceil(ry + stroke_width + 3))
        x0, y0 = max(0, int(cx) - pad_x), max(0, int(cy) - pad_y)
        x1, y1 = min(self.width, int(cx) + pad_x + 1), min(self.height, int(cy) + pad_y + 1)
        if x1 <= x0 or y1 <= y0:
            return
        scale = min(rx, ry)
        if _np is not None:
            d = _np.empty((self.height, self.width), dtype=_np.float32)
            nx = ((self._xx[y0:y1, x0:x1] + 0.5) - float(cx)) / rx
            ny = ((self._yy[y0:y1, x0:x1] + 0.5) - float(cy)) / ry
            d[y0:y1, x0:x1] = (_np.hypot(nx, ny) - 1.0) * scale
            self.draw_sdf(d, fill=fill, stroke=stroke, stroke_width=stroke_width, bbox=(x0, y0, x1, y1))
        else:
            self.draw_sdf(lambda px, py: (math.hypot((px - cx) / rx, (py - cy) / ry) - 1.0) * scale, fill=fill, stroke=stroke, stroke_width=stroke_width, bbox=(x0, y0, x1, y1))

    def draw_rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        radius: float = 0.0,
        fill: Any = None,
        stroke: Any = None,
        stroke_width: float = 0.0,
    ) -> None:
        hw, hh = max(0.5, float(w) * 0.5), max(0.5, float(h) * 0.5)
        rad = clamp(float(radius), 0.0, min(hw, hh))
        cx, cy = float(x) + hw, float(y) + hh
        pad = int(math.ceil(stroke_width + 3))
        x0, y0 = max(0, int(math.floor(x)) - pad), max(0, int(math.floor(y)) - pad)
        x1, y1 = min(self.width, int(math.ceil(x + w)) + pad + 1), min(self.height, int(math.ceil(y + h)) + pad + 1)
        if x1 <= x0 or y1 <= y0:
            return
        bx, by = hw - rad, hh - rad
        if _np is not None:
            d = _np.empty((self.height, self.width), dtype=_np.float32)
            qx = _np.abs((self._xx[y0:y1, x0:x1] + 0.5) - cx) - bx
            qy = _np.abs((self._yy[y0:y1, x0:x1] + 0.5) - cy) - by
            ox = _np.maximum(qx, 0.0)
            oy = _np.maximum(qy, 0.0)
            d[y0:y1, x0:x1] = _np.hypot(ox, oy) + _np.minimum(_np.maximum(qx, qy), 0.0) - rad
            self.draw_sdf(d, fill=fill, stroke=stroke, stroke_width=stroke_width, bbox=(x0, y0, x1, y1))
        else:
            def _rect_sdf(px: float, py: float) -> float:
                qx = abs(px - cx) - bx
                qy = abs(py - cy) - by
                return math.hypot(max(qx, 0.0), max(qy, 0.0)) + min(max(qx, qy), 0.0) - rad
            self.draw_sdf(_rect_sdf, fill=fill, stroke=stroke, stroke_width=stroke_width, bbox=(x0, y0, x1, y1))

    def draw_segment(self, x1: float, y1: float, x2: float, y2: float, *, color: Any = "#000000", width: float = 2.0) -> None:
        c = parse_color(color)
        rad = max(0.5, float(width) * 0.5)
        pad = int(math.ceil(rad + 3))
        bx0 = max(0, int(math.floor(min(x1, x2))) - pad)
        by0 = max(0, int(math.floor(min(y1, y2))) - pad)
        bx1 = min(self.width, int(math.ceil(max(x1, x2))) + pad + 1)
        by1 = min(self.height, int(math.ceil(max(y1, y2))) + pad + 1)
        if bx1 <= bx0 or by1 <= by0:
            return
        dx, dy = float(x2 - x1), float(y2 - y1)
        len2 = dx * dx + dy * dy
        if _np is not None:
            px = (self._xx[by0:by1, bx0:bx1] + 0.5) - float(x1)
            py = (self._yy[by0:by1, bx0:bx1] + 0.5) - float(y1)
            if len2 <= 1e-9:
                dist = _np.hypot(px, py)
            else:
                t = _np.clip((px * dx + py * dy) / len2, 0.0, 1.0)
                dist = _np.hypot(px - t * dx, py - t * dy)
            d = _np.empty((self.height, self.width), dtype=_np.float32)
            d[by0:by1, bx0:bx1] = dist - rad
            self.draw_sdf(d, fill=c, bbox=(bx0, by0, bx1, by1))
        else:
            for y in range(by0, by1):
                for x in range(bx0, bx1):
                    d = dist_point_to_segment(x + 0.5, y + 0.5, x1, y1, x2, y2) - rad
                    self._blend_pixel(x, y, clamp(0.5 - d), c)

    def draw_polyline(self, points: Sequence[Sequence[float]], *, color: Any = "#000000", width: float = 2.0, closed: bool = False) -> None:
        pts = [(float(p[0]), float(p[1])) for p in points if len(p) >= 2]
        if len(pts) < 2:
            return
        limit = len(pts) if closed else len(pts) - 1
        for i in range(limit):
            x1, y1 = pts[i]
            x2, y2 = pts[(i + 1) % len(pts)]
            self.draw_segment(x1, y1, x2, y2, color=color, width=width)

    def draw_polygon(self, points: Sequence[Sequence[float]], *, fill: Any = None, stroke: Any = None, stroke_width: float = 0.0) -> None:
        verts = [(float(p[0]), float(p[1])) for p in points if len(p) >= 2]
        if len(verts) < 3:
            return
        xs = [v[0] for v in verts]
        ys = [v[1] for v in verts]
        pad = int(math.ceil(stroke_width + 3))
        x0, y0 = max(0, int(math.floor(min(xs))) - pad), max(0, int(math.floor(min(ys))) - pad)
        x1, y1 = min(self.width, int(math.ceil(max(xs))) + pad + 1), min(self.height, int(math.ceil(max(ys))) + pad + 1)
        if x1 <= x0 or y1 <= y0:
            return
        fill_c = parse_color(fill) if fill is not None else None
        if fill_c is not None:
            for y in range(y0, y1):
                for x in range(x0, x1):
                    d = polygon_signed_distance(x + 0.5, y + 0.5, verts)
                    self._blend_pixel(x, y, clamp(0.5 - d), fill_c)
        if stroke is not None and stroke_width > 0:
            self.draw_polyline(verts, color=stroke, width=stroke_width, closed=True)

    def draw_gradient(self, x: float, y: float, w: float, h: float, *, start_color: Any, end_color: Any, vertical: bool = True) -> None:
        c0 = parse_color(start_color)
        c1 = parse_color(end_color)
        x0, y0 = max(0, int(math.floor(x))), max(0, int(math.floor(y)))
        x1, y1 = min(self.width, int(math.ceil(x + w))), min(self.height, int(math.ceil(y + h)))
        if x1 <= x0 or y1 <= y0:
            return
        if _np is not None:
            if vertical:
                t = ((self._yy[y0:y1, x0:x1] - y0) / max(1.0, float(h - 1)))
            else:
                t = ((self._xx[y0:y1, x0:x1] - x0) / max(1.0, float(w - 1)))
            t = _np.clip(t, 0.0, 1.0)
            a = c0[3] + (c1[3] - c0[3]) * t
            inv = 1.0 - a
            sub = self._arr[y0:y1, x0:x1]
            for ch in range(3):
                src = c0[ch] + (c1[ch] - c0[ch]) * t
                sub[..., ch] = sub[..., ch] * inv + src * a
            sub[..., 3] = _np.clip(sub[..., 3] * inv + a, 0.0, 1.0)
        else:
            for py in range(y0, y1):
                for px in range(x0, x1):
                    t = ((py - y0) / max(1.0, float(h - 1))) if vertical else ((px - x0) / max(1.0, float(w - 1)))
                    t = clamp(t)
                    col = tuple(c0[i] + (c1[i] - c0[i]) * t for i in range(4))
                    self._blend_pixel(px, py, 1.0, col)  # type: ignore[arg-type]

    def draw_noise_field(self, x: float, y: float, w: float, h: float, *, color_a: Any, color_b: Any, scale: float = 0.04, octaves: int = 3, seed: int = 11) -> None:
        c0 = parse_color(color_a)
        c1 = parse_color(color_b)
        x0, y0 = max(0, int(math.floor(x))), max(0, int(math.floor(y)))
        x1, y1 = min(self.width, int(math.ceil(x + w))), min(self.height, int(math.ceil(y + h)))
        for py in range(y0, y1):
            for px in range(x0, x1):
                n = fbm2d(px * scale, py * scale, octaves=octaves, seed=seed)
                col = tuple(c0[i] + (c1[i] - c0[i]) * n for i in range(4))
                self._blend_pixel(px, py, 1.0, col)  # type: ignore[arg-type]

    def draw_text(self, x: float, y: float, text: str, *, color: Any = "#000000", scale: int = 2) -> None:
        s = max(1, int(scale))
        c = parse_color(color)
        cursor_x = int(round(x))
        base_y = int(round(y))
        for ch in (text or "").upper():
            rows = _GLYPHS_5X7.get(ch, _GLYPHS_5X7[" "])
            for ry, mask in enumerate(rows):
                for rx in range(5):
                    if mask & (1 << (4 - rx)):
                        px0 = cursor_x + rx * s
                        py0 = base_y + ry * s
                        for dy in range(s):
                            for dx in range(s):
                                self._blend_pixel(px0 + dx, py0 + dy, 1.0, c)
            cursor_x += 6 * s

    def draw_pixels(self, pixels: Sequence[Sequence[Any]]) -> None:
        """Paint individual `(x, y, color)` entries explicitly."""
        for item in pixels:
            if len(item) >= 3:
                px, py, col = int(item[0]), int(item[1]), parse_color(item[2])
                self._blend_pixel(px, py, 1.0, col)

    def sobel_contour_rgba(self, *, edge_color: Any = "#111827", threshold: float = 0.14) -> bytes:
        """Compute Sobel edge-magnitude contours over current canvas against a white sheet."""
        lum = [[0.0] * self.width for _ in range(self.height)]
        if _np is not None:
            luma = 0.299 * self._arr[..., 0] + 0.587 * self._arr[..., 1] + 0.114 * self._arr[..., 2]
            gx = _np.zeros_like(luma)
            gy = _np.zeros_like(luma)
            if self.width >= 3 and self.height >= 3:
                gx[1:-1, 1:-1] = (
                    -luma[:-2, :-2] + luma[:-2, 2:]
                    - 2.0 * luma[1:-1, :-2] + 2.0 * luma[1:-1, 2:]
                    - luma[2:, :-2] + luma[2:, 2:]
                )
                gy[1:-1, 1:-1] = (
                    -luma[:-2, :-2] - 2.0 * luma[:-2, 1:-1] - luma[:-2, 2:]
                    + luma[2:, :-2] + 2.0 * luma[2:, 1:-1] + luma[2:, 2:]
                )
            mag = _np.clip(_np.hypot(gx, gy) - float(threshold), 0.0, 1.0)
            ec = parse_color(edge_color)
            out = _np.ones((self.height, self.width, 4), dtype=_np.float32)
            for ch in range(3):
                out[..., ch] = 1.0 - mag * (1.0 - ec[ch])
            return (_np.clip(out * 255.0 + 0.5, 0, 255).astype(_np.uint8)).tobytes()

        for y in range(self.height):
            for x in range(self.width):
                r, g, b, _ = self._arr[y][x]
                lum[y][x] = 0.299 * r + 0.587 * g + 0.114 * b
        ec = parse_color(edge_color)
        buf = bytearray(self.width * self.height * 4)
        for y in range(self.height):
            for x in range(self.width):
                mag = 0.0
                if 1 <= x < self.width - 1 and 1 <= y < self.height - 1:
                    gx = (-lum[y-1][x-1] + lum[y-1][x+1] - 2*lum[y][x-1] + 2*lum[y][x+1] - lum[y+1][x-1] + lum[y+1][x+1])
                    gy = (-lum[y-1][x-1] - 2*lum[y-1][x] - lum[y-1][x+1] + lum[y+1][x-1] + 2*lum[y+1][x] + lum[y+1][x+1])
                    mag = clamp(math.hypot(gx, gy) - threshold)
                idx = (y * self.width + x) * 4
                buf[idx] = int((1.0 - mag * (1.0 - ec[0])) * 255.0 + 0.5)
                buf[idx + 1] = int((1.0 - mag * (1.0 - ec[1])) * 255.0 + 0.5)
                buf[idx + 2] = int((1.0 - mag * (1.0 - ec[2])) * 255.0 + 0.5)
                buf[idx + 3] = 255
        return bytes(buf)

    def to_rgba_bytes(self) -> bytes:
        if _np is not None:
            return (_np.clip(self._arr * 255.0 + 0.5, 0, 255).astype(_np.uint8)).tobytes()
        buf = bytearray(self.width * self.height * 4)
        idx = 0
        for row in self._arr:
            for r, g, b, a in row:
                buf[idx] = int(clamp(r) * 255.0 + 0.5)
                buf[idx + 1] = int(clamp(g) * 255.0 + 0.5)
                buf[idx + 2] = int(clamp(b) * 255.0 + 0.5)
                buf[idx + 3] = int(clamp(a) * 255.0 + 0.5)
                idx += 4
        return bytes(buf)


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag)
    crc = zlib.crc32(data, crc) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def _filtered_scanlines(rgba_bytes: bytes, width: int, height: int) -> bytes:
    stride = width * 4
    raw = bytearray((stride + 1) * height)
    for y in range(height):
        src_off = y * stride
        dst_off = y * (stride + 1)
        raw[dst_off] = 0
        raw[dst_off + 1 : dst_off + 1 + stride] = rgba_bytes[src_off : src_off + stride]
    return zlib.compress(bytes(raw), level=6)


def encode_png(rgba_bytes: bytes, width: int, height: int) -> bytes:
    """Encode tight RGBA bytes into a standard lossless PNG binary using Python stdlib only."""
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    idat = _filtered_scanlines(rgba_bytes, width, height)
    return b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b"")


def encode_apng(frames_rgba: Sequence[bytes], width: int, height: int, *, fps: int = 12, plays: int = 0) -> bytes:
    """Encode an animated PNG (APNG) sequence using standard `acTL`/`fcTL`/`fdAT` chunks."""
    if not frames_rgba:
        raise ValueError("frames_rgba must be non-empty")
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    actl = struct.pack(">II", len(frames_rgba), max(0, int(plays)))
    out = bytearray(b"\x89PNG\r\n\x1a\n")
    out.extend(_png_chunk(b"IHDR", ihdr))
    out.extend(_png_chunk(b"acTL", actl))
    seq = 0
    delay_num = 1
    delay_den = max(1, int(fps))
    for i, frame in enumerate(frames_rgba):
        fctl = struct.pack(">IIIIIHHBB", seq, width, height, 0, 0, delay_num, delay_den, 0, 0)
        seq += 1
        out.extend(_png_chunk(b"fcTL", fctl))
        compressed = _filtered_scanlines(frame, width, height)
        if i == 0:
            out.extend(_png_chunk(b"IDAT", compressed))
        else:
            fdat = struct.pack(">I", seq) + compressed
            seq += 1
            out.extend(_png_chunk(b"fdAT", fdat))
    out.extend(_png_chunk(b"IEND", b""))
    return bytes(out)


def encode_avi_uncompressed(frames_rgba: Sequence[bytes], width: int, height: int, *, fps: int = 12) -> bytes:
    """Encode an uncompressed 24-bit BI_RGB RIFF AVI container using Python stdlib only."""
    if not frames_rgba:
        raise ValueError("frames_rgba must be non-empty")
    row_bytes = (width * 3 + 3) & ~3
    img_size = row_bytes * height
    n_frames = len(frames_rgba)
    us_per_frame = max(1, int(1_000_000 / max(1, int(fps))))

    bmp_frames: list[bytes] = []
    for rgba in frames_rgba:
        buf = bytearray(img_size)
        for y in range(height):
            src_y = height - 1 - y  # bottom-up DIB
            src_row = src_y * width * 4
            dst_row = y * row_bytes
            for x in range(width):
                si = src_row + x * 4
                di = dst_row + x * 3
                buf[di] = rgba[si + 2]
                buf[di + 1] = rgba[si + 1]
                buf[di + 2] = rgba[si]
        bmp_frames.append(bytes(buf))

    avih = struct.pack(
        "<IIIIIIIIIIIIII",
        us_per_frame, row_bytes * height * fps, 0, 0x10, n_frames, 0, 1, img_size, width, height, 0, 0, 0, 0,
    )
    strh = struct.pack(
        "<4s4sIHHIIIIIIIIhhhh",
        b"vids", b"DIB ", 0, 0, 0, 0, 1, fps, 0, n_frames, img_size, 0, 0, 0, 0, width, height,
    )
    strf = struct.pack("<IiiHHIIiiII", 40, width, height, 1, 24, 0, img_size, 0, 0, 0, 0)

    def _riff_chunk(cid: bytes, payload: bytes) -> bytes:
        pad = b"\x00" if (len(payload) & 1) else b""
        return cid + struct.pack("<I", len(payload)) + payload + pad

    def _list(tag: bytes, payload: bytes) -> bytes:
        return _riff_chunk(b"LIST", tag + payload)

    strl = _list(b"strl", _riff_chunk(b"strh", strh) + _riff_chunk(b"strf", strf))
    hdrl = _list(b"hdrl", _riff_chunk(b"avih", avih) + strl)

    movi_body = bytearray()
    idx_body = bytearray()
    offset = 4
    for frame_bytes in bmp_frames:
        chunk = _riff_chunk(b"00db", frame_bytes)
        movi_body.extend(chunk)
        idx_body.extend(struct.pack("<4sIII", b"00db", 0x10, offset, len(frame_bytes)))
        offset += len(chunk)

    movi = _list(b"movi", bytes(movi_body))
    idx1 = _riff_chunk(b"idx1", bytes(idx_body))
    return _riff_chunk(b"RIFF", b"AVI " + hdrl + movi + idx1)


def encode_wav_pcm16(samples: Sequence[float], *, sample_rate: int = 22050, channels: int = 1) -> bytes:
    """Encode normalized `[-1..1]` interleaved mono/stereo samples into standard 16-bit PCM WAV."""
    buf = io.BytesIO()
    pcm = bytearray(len(samples) * 2)
    for i, s in enumerate(samples):
        val = int(max(-1.0, min(1.0, float(s))) * 32767.0)
        struct.pack_into("<h", pcm, i * 2, val)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1 if channels <= 1 else 2)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(bytes(pcm))
    return buf.getvalue()
