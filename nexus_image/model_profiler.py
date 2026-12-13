"""External Model Zoo Profiler (`nexus_image.model_profiler`): calibrates speed, spectral quality & LoRA experts from external model folders (e.g. G:\\mdels)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

try:
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None

try:
    from PIL import Image as _PILImage
except ImportError:  # pragma: no cover
    _PILImage = None

from .micro_experts import MicroExpertRegistry
from .neural_prior import SpectralTexturePrior
from .safetensors_io import read_safetensors_header


@dataclass(slots=True)
class ModelZooProfile:
    """Compact re-profiling summary extracted from external diffusers / LoRA / depth model folders."""

    models_root: str
    flow_shift: float = 3.0
    turbo_steps: int = 4
    vae_scaling_factor: float = 0.3611
    vae_shift_factor: float = 0.1159
    vae_latent_channels: int = 16
    depth_model_arch: str = ""
    lora_count: int = 0
    ic_lora_count: int = 0
    torchscript_models: list[str] = field(default_factory=list)
    spectral_priors: dict[str, dict[str, Any]] = field(default_factory=dict)
    expert_bindings: dict[str, str] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: str) -> "ModelZooProfile":
        d = json.loads(raw)
        return cls(
            models_root=str(d.get("models_root", "")),
            flow_shift=float(d.get("flow_shift", 3.0)),
            turbo_steps=int(d.get("turbo_steps", 4)),
            vae_scaling_factor=float(d.get("vae_scaling_factor", 0.3611)),
            vae_shift_factor=float(d.get("vae_shift_factor", 0.1159)),
            vae_latent_channels=int(d.get("vae_latent_channels", 16)),
            depth_model_arch=str(d.get("depth_model_arch", "")),
            lora_count=int(d.get("lora_count", 0)),
            ic_lora_count=int(d.get("ic_lora_count", 0)),
            torchscript_models=list(d.get("torchscript_models") or ()),
            spectral_priors=dict(d.get("spectral_priors") or {}),
            expert_bindings=dict(d.get("expert_bindings") or {}),
        )

    def recommended_spec_patch(self, *, style: str | None = None) -> dict[str, Any]:
        """Return spec settings calibrated for turbo generation speed + spectral detail boost."""
        patch: dict[str, Any] = {
            "speed_profile": "turbo",
            "flow_shift": self.flow_shift,
            "detail_boost": 0.28,
            "diffusion": {
                "enabled": True,
                "sampler": "flow_turbo",
                "steps": self.turbo_steps,
                "flow_shift": self.flow_shift,
                "noise_strength": 0.62,
                "vae_scaling_factor": self.vae_scaling_factor,
            },
        }
        if style:
            patch["style"] = style
        return patch


def scan_model_zoo(models_root: str | Path = r"G:\mdels") -> dict[str, Any]:
    """Fast header-only inventory of external checkpoints, LoRAs, schedulers, depth models & showcase assets."""
    root = Path(models_root)
    if not root.exists():
        return {"exists": False, "root": str(root)}

    info: dict[str, Any] = {
        "exists": True,
        "root": str(root),
        "loras": [],
        "ic_loras": [],
        "torchscript": [],
        "showcases": [],
        "scheduler": {},
        "vae": {},
        "depth_model": {},
        "ltx_components": [],
    }

    sched_p = root / "Z-Image-Turbo" / "scheduler" / "scheduler_config.json"
    if sched_p.is_file():
        info["scheduler"] = json.loads(sched_p.read_text(encoding="utf-8"))

    vae_cfg_p = root / "Z-Image-Turbo" / "vae" / "config.json"
    if vae_cfg_p.is_file():
        info["vae"] = json.loads(vae_cfg_p.read_text(encoding="utf-8"))

    vae_st = root / "Z-Image-Turbo" / "vae" / "diffusion_pytorch_model.safetensors"
    if vae_st.is_file():
        _, t_hdr, _ = read_safetensors_header(vae_st)
        info["vae_tensor_count"] = len(t_hdr)

    dpt_cfg_p = root / "dpt-hybrid-midas" / "config.json"
    if dpt_cfg_p.is_file():
        d_cfg = json.loads(dpt_cfg_p.read_text(encoding="utf-8"))
        info["depth_model"] = {
            "architectures": d_cfg.get("architectures", []),
            "hidden_sizes": (d_cfg.get("backbone_config") or {}).get("hidden_sizes", []),
            "weights_present": (root / "dpt-hybrid-midas" / "pytorch_model.bin").is_file(),
        }

    for folder_key, sub in (("loras", "loras"), ("ic_loras", "ic-loras")):
        sub_dir = root / sub
        if sub_dir.is_dir():
            for st_file in sorted(sub_dir.rglob("*.safetensors")):
                info[folder_key].append({"name": st_file.name, "path": str(st_file), "bytes": st_file.stat().st_size})

    for pt_file in sorted(root.glob("*.torchscript.pt")):
        info["torchscript"].append({"name": pt_file.name, "path": str(pt_file), "bytes": pt_file.stat().st_size})

    assets_dir = root / "Z-Image-Turbo" / "assets"
    if assets_dir.is_dir():
        for ext in ("*.png", "*.jpg", "*.webp"):
            for img_p in sorted(assets_dir.glob(ext)):
                info["showcases"].append(str(img_p))

    ltx_dir = root / "ltx-2.5"
    if ltx_dir.is_dir():
        for st_file in sorted(ltx_dir.glob("*.safetensors")):
            info["ltx_components"].append({"name": st_file.name, "bytes": st_file.stat().st_size})

    return info


def _fit_showcase_prior(img_path: Path, kind: str, *, thumb_size: int = 192) -> SpectralTexturePrior | None:
    if _np is None or _PILImage is None or not img_path.is_file():
        return None
    with _PILImage.open(str(img_path)) as im:
        rgb_im = im.convert("RGB").resize((thumb_size, thumb_size), _PILImage.Resampling.BILINEAR)
        arr = (_np.asarray(rgb_im, dtype=_np.float32) / 255.0).clip(0.0, 1.0)
    return SpectralTexturePrior.fit_from_image(arr, kind=kind)


def profile_nexus_image(
    models_root: str | Path = r"G:\mdels",
    *,
    memory: Any | None = None,
    expert_registry: MicroExpertRegistry | None = None,
    fit_showcases: bool = True,
) -> ModelZooProfile:
    """Re-profile nexus-image scheduler, VAE scaling, LoRA micro-experts & spectral priors from `models_root`."""
    inv = scan_model_zoo(models_root)
    sched = inv.get("scheduler") or {}
    vae = inv.get("vae") or {}
    depth_info = inv.get("depth_model") or {}

    flow_shift = float(sched.get("shift", 3.0))
    vae_scale = float(vae.get("scaling_factor", 0.3611))
    vae_shift = float(vae.get("shift_factor", 0.1159))
    vae_lat = int(vae.get("latent_channels", 16))
    arch_list = depth_info.get("architectures") or []

    priors_dict: dict[str, dict[str, Any]] = {}
    root = Path(models_root)
    if fit_showcases and root.exists():
        mapping = (
            ("showcase_realistic.png", "photoreal"),
            ("showcase_rendering.png", "rendering"),
            ("showcase_editing.png", "editing"),
        )
        for fname, kind in mapping:
            pr = _fit_showcase_prior(root / "Z-Image-Turbo" / "assets" / fname, kind=kind)
            if pr is not None:
                priors_dict[kind] = json.loads(pr.to_json())
                if memory is not None:
                    pr.save_to_memory(memory)

    bindings: dict[str, str] = {}
    if root.exists():
        reg = expert_registry if expert_registry is not None else MicroExpertRegistry(memory=memory)
        bindings = reg.configure_from_model_dir(root)

    profile = ModelZooProfile(
        models_root=str(root),
        flow_shift=flow_shift,
        turbo_steps=4,
        vae_scaling_factor=vae_scale,
        vae_shift_factor=vae_shift,
        vae_latent_channels=vae_lat,
        depth_model_arch=str(arch_list[0]) if arch_list else "",
        lora_count=len(inv.get("loras") or ()),
        ic_lora_count=len(inv.get("ic_loras") or ()),
        torchscript_models=[Path(x["path"]).name for x in (inv.get("torchscript") or ())],
        spectral_priors=priors_dict,
        expert_bindings=bindings,
    )

    if memory is not None:
        try:
            ctrl = getattr(memory, "ctrl", None)
            if ctrl is not None:
                ctrl.svyaz.store.put(
                    "nexus_image_profile",
                    "active",
                    profile.to_json(),
                    namespace=ctrl.config.namespace,
                )
        except Exception:
            pass
    return profile
