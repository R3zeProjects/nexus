"""Commercial-safe FFT Spectral Texture Prior & NexusMemory style adaptation (pure NumPy BSD-3)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from typing import Any

try:
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None


DEFAULT_SPECTRAL_PROFILES: dict[str, dict[str, Any]] = {
    "fur": {
        "radial_energy": [0.18, 0.25, 0.36, 0.58, 0.85, 1.00, 0.72, 0.38],
        "channel_std": [0.065, 0.058, 0.048],
        "anisotropy": 0.42,
        "highfreq_gain": 1.18,
    },
    "feather": {
        "radial_energy": [0.14, 0.28, 0.52, 0.88, 1.00, 0.82, 0.50, 0.25],
        "channel_std": [0.060, 0.054, 0.048],
        "anisotropy": 0.55,
        "highfreq_gain": 1.22,
    },
    "snow": {
        "radial_energy": [0.40, 0.55, 0.42, 0.30, 0.26, 0.45, 0.85, 0.55],
        "channel_std": [0.040, 0.042, 0.048],
        "anisotropy": 0.12,
        "highfreq_gain": 1.05,
    },
    "aurora": {
        "radial_energy": [0.85, 0.95, 0.72, 0.48, 0.32, 0.20, 0.12, 0.08],
        "channel_std": [0.045, 0.085, 0.068],
        "anisotropy": 0.75,
        "highfreq_gain": 0.85,
    },
    "galaxy": {
        "radial_energy": [0.75, 0.88, 0.65, 0.45, 0.38, 0.55, 0.95, 0.78],
        "channel_std": [0.072, 0.062, 0.090],
        "anisotropy": 0.35,
        "highfreq_gain": 1.25,
    },
    "city": {
        "radial_energy": [0.45, 0.60, 0.78, 0.90, 0.82, 0.70, 0.52, 0.35],
        "channel_std": [0.068, 0.064, 0.075],
        "anisotropy": 0.68,
        "highfreq_gain": 1.12,
    },
    "generic": {
        "radial_energy": [0.35, 0.50, 0.65, 0.75, 0.70, 0.55, 0.38, 0.22],
        "channel_std": [0.055, 0.055, 0.055],
        "anisotropy": 0.22,
        "highfreq_gain": 1.00,
    },
}


@dataclass(frozen=True, slots=True)
class SpectralTexturePrior:
    """Learned multi-band 2D FFT spectral energy & orientation prior storable in NexusMemory."""

    kind: str = "generic"
    radial_energy: tuple[float, ...] = field(
        default_factory=lambda: tuple(DEFAULT_SPECTRAL_PROFILES["generic"]["radial_energy"])
    )
    channel_std: tuple[float, float, float] = (0.055, 0.055, 0.055)
    anisotropy: float = 0.22
    highfreq_gain: float = 1.0

    @classmethod
    def preset(cls, kind: str = "generic") -> "SpectralTexturePrior":
        key = (kind or "generic").strip().lower()
        cfg = DEFAULT_SPECTRAL_PROFILES.get(key, DEFAULT_SPECTRAL_PROFILES["generic"])
        return cls(
            kind=key,
            radial_energy=tuple(float(v) for v in cfg["radial_energy"]),
            channel_std=(float(cfg["channel_std"][0]), float(cfg["channel_std"][1]), float(cfg["channel_std"][2])),
            anisotropy=float(cfg["anisotropy"]),
            highfreq_gain=float(cfg["highfreq_gain"]),
        )

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: str) -> "SpectralTexturePrior":
        data = json.loads(raw)
        cstd = data.get("channel_std") or [0.055, 0.055, 0.055]
        return cls(
            kind=str(data.get("kind", "generic")),
            radial_energy=tuple(float(x) for x in (data.get("radial_energy") or DEFAULT_SPECTRAL_PROFILES["generic"]["radial_energy"])),
            channel_std=(float(cstd[0]), float(cstd[1]), float(cstd[2])),
            anisotropy=float(data.get("anisotropy", 0.22)),
            highfreq_gain=float(data.get("highfreq_gain", 1.0)),
        )

    @classmethod
    def fit_from_image(
        cls,
        rgb,
        *,
        mask=None,
        kind: str = "generic",
        nbins: int = 8,
    ) -> "SpectralTexturePrior":
        """Extract normalized radial FFT power bands, vertical/horizontal anisotropy & luminance stats."""
        if _np is None:
            return cls.preset(kind)
        arr = _np.asarray(rgb, dtype=_np.float32)
        if arr.ndim != 3 or arr.shape[2] < 3:
            return cls.preset(kind)
        h, w = arr.shape[:2]
        if h < 16 or w < 16:
            return cls.preset(kind)

        src = arr[..., :3]
        if mask is not None:
            m = _np.clip(_np.asarray(mask, dtype=_np.float32), 0.0, 1.0)[..., None]
            mean_c = _np.sum(src * m, axis=(0, 1), keepdims=True) / _np.maximum(1e-4, _np.sum(m))
            src = (src - mean_c) * m
        else:
            src = src - _np.mean(src, axis=(0, 1), keepdims=True)

        lum = 0.2126 * src[..., 0] + 0.7152 * src[..., 1] + 0.0722 * src[..., 2]
        spec = _np.abs(_np.fft.rfft2(lum))
        fy = _np.fft.fftfreq(h)[:, None]
        fx = _np.fft.rfftfreq(w)[None, :]
        freq_r = _np.hypot(fx, fy)
        max_r = max(1e-4, float(freq_r.max()))
        edges = _np.geomspace(1.0 / max(w, h), max_r, nbins + 1)

        bands: list[float] = []
        for b in range(nbins):
            bm = (freq_r >= edges[b]) & (freq_r < edges[b + 1] * (1.01 if b == nbins - 1 else 1.0))
            val = float(_np.mean(spec[bm])) if _np.any(bm) else 0.0
            bands.append(val)
        peak = max(1e-6, max(bands))
        bands = [round(max(0.02, b / peak), 4) for b in bands]

        v_pow = float(_np.mean(spec[_np.abs(fy) > _np.abs(fx)])) + 1e-6
        h_pow = float(_np.mean(spec[_np.abs(fx) >= _np.abs(fy)])) + 1e-6
        aniso = round(min(0.95, abs(v_pow - h_pow) / (v_pow + h_pow)), 4)

        stds = tuple(round(float(_np.clip(_np.std(src[..., ch]), 0.015, 0.14)), 4) for ch in range(3))
        hi_ratio = sum(bands[nbins // 2 :]) / max(1e-4, sum(bands[: nbins // 2 ]))
        gain = round(max(0.65, min(1.45, 0.75 + 0.45 * hi_ratio)), 4)
        return cls(kind=kind, radial_energy=tuple(bands), channel_std=stds, anisotropy=aniso, highfreq_gain=gain)

    def synthesize(self, w: int, h: int, *, seed: int = 42, amplitude: float = 0.075):
        """Synthesize spatially coherent frequency-shaped RGB micro-texture residual via inverse RFFT2."""
        if _np is None:
            return None
        if w < 8 or h < 8:
            return _np.zeros((h, w, 3), dtype=_np.float32)

        rng = _np.random.default_rng(int(seed) + 313)
        fy = _np.fft.fftfreq(h)[:, None].astype(_np.float32)
        fx = _np.fft.rfftfreq(w)[None, :].astype(_np.float32)
        freq_r = _np.hypot(fx, fy)
        max_r = max(1e-4, float(freq_r.max()))

        nbins = max(2, len(self.radial_energy))
        bin_pos = _np.clip(_np.log1p(freq_r * max(w, h) * 0.5) / max(1e-4, math.log1p(max_r * max(w, h) * 0.5)), 0.0, 1.0) * (nbins - 1)
        i0 = _np.clip(bin_pos.astype(_np.int32), 0, nbins - 2)
        frac = bin_pos - i0
        prof = _np.asarray(self.radial_energy, dtype=_np.float32)
        gain_map = prof[i0] * (1.0 - frac) + prof[i0 + 1] * frac
        # suppress DC mean
        gain_map[0, 0] = 0.0

        # Apply directional anisotropy favoring oriented micro-strands/curtains
        dir_w = 1.0 + self.anisotropy * ((_np.abs(fy) - _np.abs(fx)) / _np.maximum(1e-4, _np.abs(fx) + _np.abs(fy)))
        gain_map = _np.maximum(0.0, gain_map * dir_w)

        base_w = rng.normal(0.0, 1.0, size=(h, w)).astype(_np.float32)
        chroma_jitter = rng.normal(0.0, 0.25, size=(h, w, 3)).astype(_np.float32)
        out = _np.zeros((h, w, 3), dtype=_np.float32)
        for ch in range(3):
            chan_spatial = base_w * 0.82 + chroma_jitter[..., ch]
            spec = _np.fft.rfft2(chan_spatial) * gain_map
            rec = _np.fft.irfft2(spec, s=(h, w)).astype(_np.float32)
            std = float(_np.std(rec)) + 1e-6
            out[..., ch] = (rec / std) * (self.channel_std[ch] * float(amplitude) * 14.0 * self.highfreq_gain)
        return out

    def save_to_memory(self, memory: Any | None) -> bool:
        """Persist spectral prior recipe into NexusMemory FactStore (`spectral_prior`)."""
        if memory is None:
            return False
        try:
            ctrl = getattr(memory, "ctrl", None)
            if ctrl is not None:
                ctrl.svyaz.store.put("spectral_prior", self.kind, self.to_json(), namespace=ctrl.config.namespace)
                return True
        except Exception:
            pass
        return False

    @classmethod
    def load_from_memory(cls, memory: Any | None, kind: str = "generic") -> "SpectralTexturePrior":
        """Load learned spectral prior from NexusMemory FactStore if available, else return calibrated preset."""
        key = (kind or "generic").strip().lower()
        if memory is not None:
            try:
                ctrl = getattr(memory, "ctrl", None)
                if ctrl is not None:
                    fact = ctrl.svyaz.store.get("spectral_prior", key, namespace=ctrl.config.namespace)
                    if fact and fact.value:
                        return cls.from_json(fact.value)
            except Exception:
                pass
        return cls.preset(key)
