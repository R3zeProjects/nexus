"""On-demand loadable neural Micro-Experts bound to specific semantic image regions.

Supports loading/distilling compact residual CNN adapters from:
- Standard PyTorch checkpoints (`.pt` / `.pth`) including slice/SVD projection from larger external neural nets
- Compressed RNC matrices (`.rnc` via `nexus_simple.runtimes.weight_compression.restore_weights`)
- NumPy archives (`.npz`) or JSON specs

Each loaded Micro-Expert runs strictly inside its semantic region mask (`sky`, `water`, `foliage`,
`plumage_fur`, `architecture`, `ground_rock`), while the global rendering StyleEngine unifies the look.
"""
from __future__ import annotations

from dataclasses import InitVar, dataclass, field
import hashlib
import io
import json
import math
from numbers import Integral
from pathlib import Path
from typing import Any, Sequence

from .safetensors_io import extract_safetensors_projection_tensors, load_torch_or_bin_state_dict

try:
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None

try:
    import torch as _torch
    import torch.nn as _nn
    import torch.nn.functional as _F
except ImportError:  # pragma: no cover
    _torch = None
    _nn = None
    _F = None


VALID_REGIONS = (
    "sky",
    "water",
    "foliage",
    "plumage_fur",
    "architecture",
    "ground_rock",
)


# Compatibility anchor for the explicit CPU path only: Hero 0.7.4 with
# CPython 3.12 x86-64 and PYTHONHASHSEED=0. Legacy calls keep their own policy.
_HERO_ZERO_REGION_SEEDS = {
    "sky": 664075299,
    "water": 542723751,
    "foliage": 425360922,
    "plumage_fur": 1414664352,
    "architecture": 1771655047,
    "ground_rock": 380610834,
}


def _seeded_kernel_seed(region: str, seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**64:
        raise ValueError("cpu_expert_seed must be an integer in [0, 2**64-1], not bool")
    seed = int(seed)
    if seed == 0 and region in _HERO_ZERO_REGION_SEEDS:
        return _HERO_ZERO_REGION_SEEDS[region]
    payload = seed.to_bytes(8, "big") + region.encode("utf-8")
    return int.from_bytes(hashlib.sha256(b"nexus/f12/cpu-expert/v1\0" + payload).digest()[:16], "big")


def _init_region_kernels_np(
    region: str, *, in_ch: int = 7, hidden: int = 16, kernel_seed: int | None = None,
) -> dict[str, Any]:
    """Build domain-specialized residual conv weights for PyTorch and NumPy."""
    if kernel_seed is None:
        kernel_seed = abs(hash(region)) % (2**31) + 101
    rng = _np.random.default_rng(kernel_seed)
    # w1: (hidden, in_ch, 3, 3), b1: (hidden,), w2: (3, hidden, 1, 1), b2: (3,)
    w1 = rng.normal(0.0, 0.04, size=(hidden, in_ch, 3, 3)).astype(_np.float32)
    b1 = _np.zeros((hidden,), dtype=_np.float32)
    w2 = rng.normal(0.0, 0.04, size=(3, hidden, 1, 1)).astype(_np.float32)
    b2 = _np.zeros((3,), dtype=_np.float32)

    # Inject structured edge/orientation filters tuned per semantic region:
    # Channels: 0=R, 1=G, 2=B, 3=Depth, 4=NormalX, 5=NormalY, 6=Roughness
    if region == "water":
        # Horizontal capillary wave sharpener on RGB luminance + Fresnel depth
        for ch in range(3):
            w1[ch, ch, :, :] = _np.array([[0.0, -0.35, 0.0], [0.1, 0.70, 0.1], [0.0, -0.35, 0.0]], dtype=_np.float32)
            w2[ch, ch, 0, 0] = 0.22
        w1[3, 3, :, :] = _np.array([[0.0, -0.2, 0.0], [0.0, 0.4, 0.0], [0.0, -0.2, 0.0]], dtype=_np.float32)
        w2[2, 3, 0, 0] = 0.15
    elif region == "plumage_fur":
        # Directional anisotropic micro-detail guided by surface normals (Nx, Ny)
        for ch in range(3):
            w1[ch, ch, :, :] = _np.array([[-0.18, 0.0, -0.18], [-0.08, 0.62, -0.08], [-0.18, 0.0, -0.18]], dtype=_np.float32)
            w2[ch, ch, 0, 0] = 0.20
        w1[4, 4, 1, 1] = 0.35  # Nx sensitivity
        w1[5, 5, 1, 1] = 0.35  # Ny sensitivity
        w2[0, 4, 0, 0] = 0.06
        w2[1, 4, 0, 0] = 0.04
    elif region == "foliage":
        # Multi-directional Laplacian leaf/needle crispness + G/B chlorophyll depth pop
        for ch in range(3):
            w1[ch, ch, :, :] = _np.array([[-0.12, -0.18, -0.12], [-0.18, 1.20, -0.18], [-0.12, -0.18, -0.12]], dtype=_np.float32)
            w2[ch, ch, 0, 0] = 0.18
        w2[1, 1, 0, 0] = 0.26
    elif region == "architecture":
        # Orthogonal horizontal+vertical edge crispness for mullions, roofs & neon trims
        for ch in range(3):
            w1[ch, ch, :, :] = _np.array([[0.0, -0.25, 0.0], [-0.25, 1.00, -0.25], [0.0, -0.25, 0.0]], dtype=_np.float32)
            w2[ch, ch, 0, 0] = 0.22
    elif region == "ground_rock":
        # Ridge fracture & shadow-cavity contrast filter
        for ch in range(3):
            w1[ch, ch, :, :] = _np.array([[-0.2, -0.1, -0.2], [-0.1, 1.2, -0.1], [-0.2, -0.1, -0.2]], dtype=_np.float32)
            w2[ch, ch, 0, 0] = 0.18
    else:  # sky
        # Smooth horizontal gradient & star halo soft-blend
        for ch in range(3):
            w1[ch, ch, :, :] = _np.array([[0.05, 0.10, 0.05], [0.10, -0.60, 0.10], [0.05, 0.10, 0.05]], dtype=_np.float32)
            w2[ch, ch, 0, 0] = -0.06

    return {"w1": w1, "b1": b1, "w2": w2, "b2": b2}


if _nn is not None:

    class _MicroRegionConvNet(_nn.Module):
        """Lightweight 2-layer PyTorch residual ConvNet expert for region-specific refinement."""

        def __init__(self, in_ch: int = 7, hidden: int = 16) -> None:
            super().__init__()
            self.conv1 = _nn.Conv2d(in_ch, hidden, kernel_size=3, padding=1)
            self.conv2 = _nn.Conv2d(hidden, 3, kernel_size=1)

        def forward(self, x):
            h = _F.silu(self.conv1(x))
            # Soft bounded residual delta in [-0.18, 0.18]
            return _torch.tanh(self.conv2(h)) * 0.18


def project_external_state_dict(state_dict: dict[str, Any], *, in_ch: int = 7, hidden: int = 16) -> dict[str, Any]:
    """Adapt weights from any standard PyTorch/external CNN checkpoint into MicroRegionConvNet shapes."""
    if _np is None:
        return {}
    tensors = []
    for k, v in state_dict.items():
        if hasattr(v, "detach"):
            arr = v.detach().cpu().numpy().astype(_np.float32)
        elif isinstance(v, _np.ndarray):
            arr = v.astype(_np.float32)
        else:
            continue
        tensors.append((str(k), arr))

    # Direct exact match check
    by_name = dict(tensors)
    if {"conv1.weight", "conv1.bias", "conv2.weight", "conv2.bias"}.issubset(by_name):
        return {k: by_name[k] for k in ("conv1.weight", "conv1.bias", "conv2.weight", "conv2.bias")}

    # Extract convolutional OR 2D linear/MLP weight matrices from generic external models (ResNet/UNet/ViT/LoRA)
    conv_like = [(n, a) for n, a in tensors if a.ndim == 4 and a.shape[2] >= 1 and a.shape[3] >= 1]
    lin_like = [(n, a) for n, a in tensors if a.ndim == 2 and min(a.shape) >= 2]
    lora_like = [(n, a) for n, a in lin_like if "lora" in n.lower()]
    base = _init_region_kernels_np("generic", in_ch=in_ch, hidden=hidden)
    w1, b1, w2, b2 = base["w1"].copy(), base["b1"].copy(), base["w2"].copy(), base["b2"].copy()

    if conv_like:
        _, src1 = conv_like[0]
        kh, kw = min(3, src1.shape[2]), min(3, src1.shape[3])
        oc, ic = min(hidden, src1.shape[0]), min(in_ch, src1.shape[1])
        s1_norm = src1[:oc, :ic, :kh, :kw]
        std1 = float(_np.std(s1_norm)) or 1.0
        w1[:oc, :ic, :kh, :kw] = w1[:oc, :ic, :kh, :kw] * 0.55 + (s1_norm / max(0.05, std1)) * 0.08
        if len(conv_like) > 1:
            _, src2 = conv_like[-1]
            oc2, ic2 = min(3, src2.shape[0]), min(hidden, src2.shape[1])
            cy, cx = src2.shape[2] // 2, src2.shape[3] // 2
            s2_norm = src2[:oc2, :ic2, cy, cx]
            std2 = float(_np.std(s2_norm)) or 1.0
            w2[:oc2, :ic2, 0, 0] = w2[:oc2, :ic2, 0, 0] * 0.55 + (s2_norm / max(0.05, std2)) * 0.08
    elif lora_like or lin_like:
        src_list = lora_like or lin_like
        _, l1 = src_list[0]
        oc, ic = min(hidden, l1.shape[0]), min(in_ch, l1.shape[1])
        l1_sub = l1[:oc, :ic]
        std1 = float(_np.std(l1_sub)) or 1.0
        w1[:oc, :ic, 1, 1] = w1[:oc, :ic, 1, 1] * 0.65 + (l1_sub / max(0.05, std1)) * 0.06
        if len(src_list) > 1:
            _, l2 = src_list[-1]
            oc2, ic2 = min(3, l2.shape[0]), min(hidden, l2.shape[1])
            l2_sub = l2[:oc2, :ic2]
            std2 = float(_np.std(l2_sub)) or 1.0
            w2[:oc2, :ic2, 0, 0] = w2[:oc2, :ic2, 0, 0] * 0.65 + (l2_sub / max(0.05, std2)) * 0.06

    return {"conv1.weight": w1, "conv1.bias": b1, "conv2.weight": w2, "conv2.bias": b2}


@dataclass(slots=True)
class MicroRegionExpert:
    """Loaded neural micro-expert specialized for one semantic canvas region."""

    region: str
    source: str = "builtin_distilled"
    backend: str = "torch"
    strength: float = 0.65
    weights_np: dict[str, Any] = field(default_factory=dict)
    torch_module: Any = None
    in_ch: int = 7
    hidden: int = 16
    _cpu_expert_seed: InitVar[int | None] = None

    def __post_init__(self, _cpu_expert_seed: int | None = None) -> None:
        if _np is None:
            return
        kernel_seed = None
        if _cpu_expert_seed is not None:
            if self.weights_np or self.torch_module is not None:
                raise ValueError("seeded CPU experts cannot use external weights or a Torch module")
            kernel_seed = _seeded_kernel_seed(self.region, _cpu_expert_seed)
        if not self.weights_np:
            raw = _init_region_kernels_np(self.region, in_ch=self.in_ch, hidden=self.hidden, kernel_seed=kernel_seed)
            self.weights_np = {
                "conv1.weight": raw["w1"],
                "conv1.bias": raw["b1"],
                "conv2.weight": raw["w2"],
                "conv2.bias": raw["b2"],
            }
        if _cpu_expert_seed is not None:
            self.backend = "numpy"
            return
        if _torch is not None and self.torch_module is None:
            net = _MicroRegionConvNet(in_ch=self.in_ch, hidden=self.hidden)
            with _torch.no_grad():
                net.conv1.weight.copy_(_torch.from_numpy(self.weights_np["conv1.weight"]))
                net.conv1.bias.copy_(_torch.from_numpy(self.weights_np["conv1.bias"]))
                net.conv2.weight.copy_(_torch.from_numpy(self.weights_np["conv2.weight"]))
                net.conv2.bias.copy_(_torch.from_numpy(self.weights_np["conv2.bias"]))
            net.eval()
            self.torch_module = net
            self.backend = "torch"
        elif _torch is None:
            self.backend = "numpy"

    def save_pt(self, path: str | Path) -> str:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if _torch is not None and self.torch_module is not None:
            _torch.save(self.torch_module.state_dict(), str(out))
        elif _np is not None:
            _np.savez(str(out.with_suffix(".npz")), **self.weights_np)
        return str(out)

    def save_npz(self, path: str | Path) -> str:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        _np.savez(str(out), **self.weights_np)
        return str(out)

    def distill_from_pair(
        self,
        input_rgb,
        target_rgb,
        *,
        region_mask=None,
        depth_norm=None,
        normals=None,
        roughness=None,
        steps: int = 20,
        lr: float = 0.03,
    ) -> dict[str, Any]:
        """Fine-tune / distill this regional micro-expert from an external teacher target image inside `region_mask`."""
        if _np is None:
            return {"initial_mse": 0.0, "final_mse": 0.0, "steps": 0, "backend": "none"}
        src = _np.asarray(input_rgb, dtype=_np.float32)[..., :3]
        tgt = _np.asarray(target_rgb, dtype=_np.float32)[..., :3]
        h, w = src.shape[:2]
        mask = _np.clip(_np.asarray(region_mask, dtype=_np.float32), 0.0, 1.0) if region_mask is not None else _np.ones((h, w), dtype=_np.float32)
        d_ch = _np.asarray(depth_norm, dtype=_np.float32) if depth_norm is not None else _np.zeros((h, w), dtype=_np.float32)
        nx_ch = normals[..., 0].astype(_np.float32) if normals is not None else _np.zeros((h, w), dtype=_np.float32)
        ny_ch = normals[..., 1].astype(_np.float32) if normals is not None else _np.zeros((h, w), dtype=_np.float32)
        r_ch = _np.asarray(roughness, dtype=_np.float32) if roughness is not None else _np.full((h, w), 0.65, dtype=_np.float32)

        feat = _np.stack([src[..., 0], src[..., 1], src[..., 2], d_ch, nx_ch, ny_ch, r_ch], axis=0).astype(_np.float32)
        denom = max(1e-4, float(_np.sum(mask)) * 3.0)
        init_mse = float(_np.sum(((src - tgt) ** 2) * mask[..., None]) / denom)

        if _torch is not None and self.torch_module is not None:
            self.torch_module.train()
            xt = _torch.from_numpy(feat[None, ...]).float()
            src_t = _torch.from_numpy(src.transpose(2, 0, 1)[None, ...])
            tgt_t = _torch.from_numpy(tgt.transpose(2, 0, 1)[None, ...])
            m_t = _torch.from_numpy(mask[None, None, ...])
            opt = _torch.optim.Adam(self.torch_module.parameters(), lr=float(lr))
            for _ in range(max(1, int(steps))):
                opt.zero_grad()
                pred = _torch.clamp(src_t + self.torch_module(xt) * m_t * float(self.strength), 0.0, 1.0)
                loss = _torch.sum(((pred - tgt_t) ** 2) * m_t) / max(1e-4, float(_torch.sum(m_t).item()) * 3.0)
                loss.backward()
                opt.step()
            self.torch_module.eval()
            with _torch.no_grad():
                pred_f = _torch.clamp(src_t + self.torch_module(xt) * m_t * float(self.strength), 0.0, 1.0)
                final_mse = float((_torch.sum(((pred_f - tgt_t) ** 2) * m_t) / max(1e-4, float(_torch.sum(m_t).item()) * 3.0)).item())
                self.weights_np = {
                    "conv1.weight": self.torch_module.conv1.weight.detach().cpu().numpy().copy(),
                    "conv1.bias": self.torch_module.conv1.bias.detach().cpu().numpy().copy(),
                    "conv2.weight": self.torch_module.conv2.weight.detach().cpu().numpy().copy(),
                    "conv2.bias": self.torch_module.conv2.bias.detach().cpu().numpy().copy(),
                }
            return {"initial_mse": init_mse, "final_mse": final_mse, "steps": int(steps), "backend": "torch"}

        return {"initial_mse": init_mse, "final_mse": init_mse, "steps": 0, "backend": "numpy"}

    def apply_to_region(
        self,
        rgb,
        *,
        region_mask,
        depth_norm=None,
        normals=None,
        roughness=None,
    ):
        """Run neural ConvNet delta strictly over `region_mask` ROI and blend smoothly."""
        if _np is None or region_mask is None:
            return rgb
        mask = _np.clip(_np.asarray(region_mask, dtype=_np.float32), 0.0, 1.0)
        if float(mask.max()) <= 0.02:
            return rgb

        h, w = rgb.shape[:2]
        d_ch = _np.asarray(depth_norm, dtype=_np.float32) if depth_norm is not None else _np.zeros((h, w), dtype=_np.float32)
        if normals is not None:
            n_arr = _np.asarray(normals, dtype=_np.float32)
            nx_ch, ny_ch = n_arr[..., 0], n_arr[..., 1]
        else:
            nx_ch = _np.zeros((h, w), dtype=_np.float32)
            ny_ch = _np.zeros((h, w), dtype=_np.float32)
        r_ch = _np.asarray(roughness, dtype=_np.float32) if roughness is not None else _np.full((h, w), 0.65, dtype=_np.float32)

        rgb_f = _np.asarray(rgb, dtype=_np.float32)
        feat = _np.stack([rgb_f[..., 0], rgb_f[..., 1], rgb_f[..., 2], d_ch, nx_ch, ny_ch, r_ch], axis=0).astype(_np.float32)  # (7, H, W)
        if _torch is not None and self.torch_module is not None:
            with _torch.no_grad():
                xt = _torch.from_numpy(feat[None, ...]).float()  # (1, 7, H, W)
                delta_t = self.torch_module(xt)[0].permute(1, 2, 0).cpu().numpy()
        else:
            # Pure NumPy fallback executing exact Conv2d(3x3) -> SiLU -> Conv2d(1x1)
            w1 = self.weights_np["conv1.weight"]
            b1 = self.weights_np["conv1.bias"]
            w2 = self.weights_np["conv2.weight"][..., 0, 0]  # (3, hidden)
            b2 = self.weights_np["conv2.bias"]
            padded = _np.pad(feat, ((0, 0), (1, 1), (1, 1)), mode="edge")
            hidden_map = _np.zeros((w1.shape[0], h, w), dtype=_np.float32)
            for ky in range(3):
                for kx in range(3):
                    patch = padded[:, ky : ky + h, kx : kx + w]
                    hidden_map += _np.einsum("oc,chw->ohw", w1[:, :, ky, kx], patch)
            hidden_map += b1[:, None, None]
            silu = hidden_map / (1.0 + _np.exp(-_np.clip(hidden_map, -20.0, 20.0)))
            out_map = _np.einsum("co,ohw->chw", w2, silu) + b2[:, None, None]
            delta_t = _np.tanh(out_map.transpose(1, 2, 0)) * 0.18

        eff_mask = mask[..., None] * float(self.strength)
        return _np.clip(rgb + delta_t * eff_mask, 0.0, 1.0)


class MicroExpertRegistry:
    """Lazy loader & memory-linked registry of region-specific MicroRegionExperts."""

    FACT_ENTITY = "micro_expert_registry"

    def __init__(self, weights_dir: str | Path | None = None, *, memory: Any | None = None) -> None:
        self.weights_dir = Path(weights_dir) if weights_dir is not None else None
        self.memory = memory
        self._loaded: dict[str, MicroRegionExpert] = {}
        self._custom_sources: dict[str, tuple[str, float]] = {}

    def register_external(self, region: str, checkpoint_path: str | Path, *, strength: float = 0.72) -> None:
        """Bind an external PyTorch `.pt`/`.pth`, `.npz`, or compressed `.rnc` weight file to a region."""
        reg = str(region).strip().lower()
        p = str(Path(checkpoint_path))
        self._custom_sources[reg] = (p, float(strength))
        self._loaded.pop(reg, None)
        if self.memory is not None:
            try:
                ctrl = getattr(self.memory, "ctrl", None)
                if ctrl is not None:
                    ctrl.svyaz.store.put(
                        self.FACT_ENTITY,
                        f"expert:{reg}",
                        json.dumps({"path": p, "strength": float(strength)}, ensure_ascii=False),
                        namespace=ctrl.config.namespace,
                    )
            except Exception:
                pass

    def _load_file_weights(self, path: Path) -> dict[str, Any]:
        suf = path.suffix.lower()
        if suf == ".safetensors":
            extracted, _ = extract_safetensors_projection_tensors(path)
            if extracted:
                return project_external_state_dict(extracted)
        if suf in (".pt", ".pth", ".bin"):
            sd = load_torch_or_bin_state_dict(path)
            if sd:
                return project_external_state_dict(sd)
        if suf == ".rnc":
            from nexus_simple.vendor import _ensure_vendor_path
            _ensure_vendor_path()
            from rnc5 import logical, parse_physical
            mats = logical(parse_physical(path.read_bytes()))
            return project_external_state_dict(mats)
        if suf == ".npz" and _np is not None:
            with _np.load(str(path), allow_pickle=False) as data:
                mats = {k: data[k] for k in data.files}
            return project_external_state_dict(mats)
        return {}

    def configure_from_model_dir(self, models_root: str | Path) -> dict[str, str]:
        """Auto-bind matching LoRA / VAE / depth checkpoints from a model directory (e.g. G:\\mdels)."""
        root = Path(models_root)
        if not root.exists():
            return {}
        candidates: dict[str, list[str]] = {
            "sky": ["Z-Image-Turbo/vae/diffusion_pytorch_model.safetensors"],
            "water": ["ic-loras/upscale/ltx2.3_upscale_ic-lora_06250.safetensors", "loras/soft-enhance-style/LTX2.3_Soft_Enhance.safetensors"],
            "foliage": ["loras/fantasy-painterly-style/Fantasy_Painterly.safetensors", "loras/fantasy-realism-style/Fantasy_Realism.safetensors"],
            "plumage_fur": ["loras/fantasy-realism-style/Fantasy_Realism.safetensors", "loras/cozy-felt-style/CozyFelt.safetensors"],
            "architecture": ["loras/cinematic-cyberpunk-style/Cinematic_sci-fi-cyberpunk.safetensors", "ic-loras/3d-render-to-real/3DREAL-strong-v2.safetensors"],
            "ground_rock": ["ic-loras/3d-render-to-real/3DREAL-strong-v2.safetensors", "dpt-hybrid-midas/pytorch_model.bin"],
        }
        bound: dict[str, str] = {}
        for region, rel_list in candidates.items():
            for rel in rel_list:
                cand = root / rel
                if cand.is_file():
                    self.register_external(region, cand, strength=0.68)
                    bound[region] = str(cand)
                    break
        return bound

    def get_expert(self, region: str) -> MicroRegionExpert:
        """Lazy-load on demand only when a scene actually contains pixels for `region`."""
        reg = str(region).strip().lower()
        if reg in self._loaded:
            return self._loaded[reg]

        src_path: Path | None = None
        strength = 0.65
        if reg in self._custom_sources:
            src_path = Path(self._custom_sources[reg][0])
            strength = self._custom_sources[reg][1]
        elif self.memory is not None:
            try:
                ctrl = getattr(self.memory, "ctrl", None)
                if ctrl is not None:
                    fact = ctrl.svyaz.store.get(self.FACT_ENTITY, f"expert:{reg}", namespace=ctrl.config.namespace)
                    if fact and fact.value:
                        meta = json.loads(fact.value)
                        cand = Path(meta.get("path", ""))
                        if cand.is_file():
                            src_path = cand
                            strength = float(meta.get("strength", 0.72))
            except Exception:
                pass
        if src_path is None and self.weights_dir is not None:
            for ext in (".safetensors", ".pt", ".pth", ".bin", ".rnc", ".npz"):
                cand = self.weights_dir / f"{reg}_expert{ext}"
                if cand.is_file():
                    src_path = cand
                    break

        if src_path is not None and src_path.is_file():
            w_np = self._load_file_weights(src_path)
            if w_np:
                expert = MicroRegionExpert(region=reg, source=f"file:{src_path.name}", strength=strength, weights_np=w_np)
                self._loaded[reg] = expert
                return expert

        expert = MicroRegionExpert(region=reg, source="builtin_distilled", strength=strength)
        self._loaded[reg] = expert
        return expert

    def apply_active_regions(
        self,
        rgb,
        region_masks: dict[str, Any],
        *,
        depth_norm=None,
        normals=None,
        roughness=None,
    ) -> tuple[Any, list[dict[str, str]]]:
        """Lazy-load and apply only experts whose semantic masks are non-empty on the canvas."""
        if _np is None or not region_masks:
            return rgb, []
        out = rgb.copy()
        applied: list[dict[str, str]] = []
        for region, rmask in region_masks.items():
            if rmask is None or float(_np.max(rmask)) <= 0.03:
                continue
            expert = self.get_expert(region)
            out = expert.apply_to_region(
                out,
                region_mask=rmask,
                depth_norm=depth_norm,
                normals=normals,
                roughness=roughness,
            )
            applied.append({"region": region, "source": expert.source, "backend": expert.backend})
        return out, applied

    def list_experts(self) -> list[dict[str, Any]]:
        """Report all semantic regions, registered custom checkpoint sources, and loaded backend status."""
        rows: list[dict[str, Any]] = []
        for reg in VALID_REGIONS:
            loaded = self._loaded.get(reg)
            custom = self._custom_sources.get(reg)
            rows.append({
                "region": reg,
                "loaded": loaded is not None,
                "source": loaded.source if loaded else (f"file:{Path(custom[0]).name}" if custom else "builtin_distilled"),
                "backend": loaded.backend if loaded else ("torch" if _torch is not None else "numpy"),
            })
        return rows
