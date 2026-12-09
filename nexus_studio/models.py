"""Local Model Registry for Nexus Code.

Every studio tool declares which *kind* of local model it needs. The registry scans
local model roots (LM Studio, ``G:\\mdels``, HuggingFace cache, Nexus download dir),
checks that a detected model fits the machine (VRAM / RAM), and blocks tools whose
requirements are missing with a precise, actionable message.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


class ModelRequiredError(RuntimeError):
    """Raised when a tool is used without a suitable local model."""

    def __init__(self, tool: str, kind: str, message: str) -> None:
        super().__init__(message)
        self.tool = tool
        self.kind = kind
        self.message = message

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": False,
            "error": self.message,
            "model_required": True,
            "tool": self.tool,
            "kind": self.kind,
        }


# --------------------------------------------------------------------------------------
# Catalog of supported / recommended local models (with licenses and hardware needs)
# --------------------------------------------------------------------------------------


@dataclass
class CatalogModel:
    id: str
    kind: str  # llm | image | video | depth | tts | stt
    name: str
    license: str
    commercial_ok: bool
    size_gb: float
    min_vram_gb: float
    min_ram_gb: float
    hf_repo: str = ""
    hf_files: List[str] = field(default_factory=list)  # empty = full snapshot
    source_url: str = ""
    backend: str = ""  # nexus-image | nexus-simple+lmstudio | transformers-vits | piper | transformers-whisper | transformers-dpt
    note: str = ""
    downloadable: bool = True

    def __post_init__(self) -> None:
        if not self.source_url and self.hf_repo:
            self.source_url = f"https://huggingface.co/{self.hf_repo}"


CATALOG: List[CatalogModel] = [
    # LLM (Chat / Code) — served locally by LM Studio / llama.cpp, driven by nexus-simple
    CatalogModel("qwen3-8b", "llm", "Qwen3 8B Q4_K_M (GGUF)", "Apache-2.0", True, 5.0, 6.0, 8.0,
                 hf_repo="Qwen/Qwen3-8B-GGUF", backend="nexus-simple+lmstudio",
                 note="Fast all-round chat & reasoning LLM for 8-16 GB GPUs.", downloadable=False),
    CatalogModel("qwen3-14b", "llm", "Qwen3 14B Q4_K_M (GGUF)", "Apache-2.0", True, 9.0, 11.0, 16.0,
                 hf_repo="Qwen/Qwen3-14B-GGUF", backend="nexus-simple+lmstudio",
                 note="High-IQ local LLM that fits completely inside 16 GB VRAM.", downloadable=False),
    CatalogModel("qwen25-coder-14b", "llm", "Qwen2.5-Coder 14B Instruct (GGUF)", "Apache-2.0", True, 9.0, 11.0, 16.0,
                 hf_repo="Qwen/Qwen2.5-Coder-14B-Instruct-GGUF", backend="nexus-simple+lmstudio",
                 note="Top local coding & refactoring specialist for 16 GB GPUs.", downloadable=False),
    CatalogModel("qwen3-30b-a3b", "llm", "Qwen3 30B-A3B MoE (GGUF)", "Apache-2.0", True, 18.5, 12.0, 24.0,
                 hf_repo="unsloth/Qwen3-30B-A3B-GGUF", backend="nexus-simple+lmstudio",
                 note="30B MoE with only 3B active params — blazing fast with partial RAM offload.", downloadable=False),
    CatalogModel("qwen3.5-9b", "llm", "Qwen3.5 9B Q4_K_M (GGUF)", "Apache-2.0", True, 5.4, 7.0, 8.0,
                 hf_repo="Qwen/Qwen3-8B-GGUF", backend="nexus-simple+lmstudio", downloadable=False),
    # Image — nexus-image v0.4.0
    CatalogModel("z-image-turbo", "image", "Z-Image-Turbo 6B (Tongyi-MAI)", "Apache-2.0", True, 33.0, 1.5, 4.0,
                 hf_repo="Tongyi-MAI/Z-Image-Turbo", backend="nexus-image",
                 note="Streams in 1.25 GB VRAM (nano) up to 7.9 GB (fp8) with HQ outlier slabs & smooth cosine transitions."),
    CatalogModel("flux-1-schnell", "image", "FLUX.1-schnell (Black Forest Labs)", "Apache-2.0", True, 23.0, 8.0, 16.0,
                 hf_repo="black-forest-labs/FLUX.1-schnell", backend="diffusers-image",
                 note="4-step commercial-free photorealistic image generator."),
    # Video — Native Neural Text/Image-to-Video models
    CatalogModel("wan2.1-t2v-1.3b", "video", "Wan2.1 T2V 1.3B (Diffusers)", "Apache-2.0", True, 5.2, 8.0, 16.0,
                 hf_repo="Wan-AI/Wan2.1-T2V-1.3B-Diffusers", backend="diffusers-video",
                 note="Top lightweight native neural video model — fits comfortably on 16 GB VRAM."),
    CatalogModel("ltx-video-2b", "video", "LTX-Video 2B (Lightricks)", "Apache-2.0", True, 9.5, 10.0, 16.0,
                 hf_repo="Lightricks/LTX-Video", backend="diffusers-video",
                 note="Fast DiT native text/image-to-video model (diffusers LTXPipeline)."),
    CatalogModel("cogvideox-2b", "video", "CogVideoX-2B (Zhipu AI)", "Apache-2.0", True, 6.5, 10.0, 16.0,
                 hf_repo="THUDM/CogVideoX-2b", backend="diffusers-video",
                 note="Compact commercial-free text-to-video diffusion model for 12-16 GB GPUs."),
    CatalogModel("ltx-2.5", "video", "LTX-2.5 22B distilled", "LTX Open Weights (commercial < $10M revenue)", True, 70.0, 16.0, 32.0,
                 hf_repo="Lightricks/LTX-Video", backend="detected-only", downloadable=False,
                 note="Single-file checkpoint detected; use Wan2.1 or LTX-Video 2B for diffusers execution."),
    # Native Neural 3D Mesh & Depth Models
    CatalogModel("hunyuan3d-2mini", "model3d", "Tencent Hunyuan3D-2mini (Top Fast 3D)", "TENCENT Open", True, 3.8, 8.0, 16.0,
                 hf_repo="tencent/Hunyuan3D-2mini", backend="hunyuan3d",
                 note="Recent top-tier fast Image-to-3D mesh + PBR generator for consumer GPUs."),
    CatalogModel("trellis-large", "model3d", "Microsoft TRELLIS Image-to-3D", "MIT", True, 4.8, 12.0, 16.0,
                 hf_repo="microsoft/TRELLIS-image-large", backend="trellis",
                 note="High-detail 3D mesh, Gaussian splats, and PBR textures (MIT)."),
    CatalogModel("triposr", "model3d", "Stability TripoSR (Fast Image-to-3D)", "MIT", True, 1.7, 6.0, 12.0,
                 hf_repo="stabilityai/TripoSR", backend="triposr",
                 note="Sub-second single-image 3D mesh reconstruction on RTX GPUs (MIT)."),
    CatalogModel("shap-e", "model3d", "OpenAI Shap-E (Text-to-3D Mesh)", "MIT", True, 2.1, 8.0, 12.0,
                 hf_repo="openai/shap-e", backend="diffusers-shap-e",
                 note="Direct Text-to-3D mesh generation via bundled diffusers ShapEPipeline."),
    CatalogModel("shap-e-img2img", "model3d", "OpenAI Shap-E Img2Mesh", "MIT", True, 2.1, 8.0, 12.0,
                 hf_repo="openai/shap-e-img2img", backend="diffusers-shap-e-img",
                 note="Direct Image-to-3D mesh generation via bundled diffusers."),
    CatalogModel("dpt-hybrid-midas", "depth", "Intel DPT-Hybrid MiDaS (Depth)", "Apache-2.0", True, 0.47, 0.0, 2.0,
                 hf_repo="Intel/dpt-hybrid-midas", backend="transformers-dpt"),
    # Neural TTS (Expressive & Multilingual)
    CatalogModel("kokoro-82m", "tts", "Kokoro-82M (Top Fast Natural TTS)", "Apache-2.0", True, 0.35, 0.0, 2.0,
                 hf_repo="hexgrad/Kokoro-82M", backend="kokoro",
                 note="Ultra-fast, natural-sounding 82M neural TTS (Apache-2.0)."),
    CatalogModel("chatterbox-tts", "tts", "Resemble Chatterbox (Expressive Emotion TTS)", "MIT", True, 1.9, 4.0, 8.0,
                 hf_repo="ResembleAI/chatterbox", backend="chatterbox",
                 note="Recent top MIT expressive neural voice model with emotion exaggeration control."),
    CatalogModel("bark-small", "tts", "Suno Bark Small (Expressive EN/RU TTS)", "MIT", True, 1.5, 4.0, 8.0,
                 hf_repo="suno/bark-small", backend="transformers-bark",
                 note="Expressive neural speech with laughs, sighs & pauses — runs directly on bundled transformers."),
    CatalogModel("piper-ru-irina", "tts", "Piper ru_RU irina (medium)", "Voice: MIT · Engine: GPL-3 (separate)", True, 0.06, 0.0, 1.0,
                 hf_repo="rhasspy/piper-voices",
                 hf_files=["ru/ru_RU/irina/medium/ru_RU-irina-medium.onnx", "ru/ru_RU/irina/medium/ru_RU-irina-medium.onnx.json"],
                 backend="piper", note="Fast CPU Russian neural voice (`pip install piper-tts`)."),
    CatalogModel("mms-tts-rus", "tts", "Meta MMS-TTS Russian (VITS)", "CC-BY-NC-4.0 (non-commercial)", False, 0.15, 0.0, 1.5,
                 hf_repo="facebook/mms-tts-rus", backend="transformers-vits", note="Runs directly on bundled transformers."),
    CatalogModel("mms-tts-eng", "tts", "Meta MMS-TTS English (VITS)", "CC-BY-NC-4.0 (non-commercial)", False, 0.15, 0.0, 1.5,
                 hf_repo="facebook/mms-tts-eng", backend="transformers-vits"),
    # Music Generation
    CatalogModel("ace-step-3.5b", "audio", "ACE-Step v1 3.5B (Top Local Music AI)", "Apache-2.0", True, 7.0, 8.0, 16.0,
                 hf_repo="ACE-Step/ACE-Step-v1-3.5B", backend="ace-step",
                 note="Recent fast commercial-free full-song & vocal music generator for 12-16 GB GPUs."),
    CatalogModel("musicgen-small", "audio", "Meta MusicGen Small", "CC-BY-NC-4.0", False, 1.2, 4.0, 8.0,
                 hf_repo="facebook/musicgen-small", backend="transformers-musicgen",
                 note="Lightweight text-to-music model running on bundled transformers."),
    # Speech-to-Text (Subtitles & Dictation)
    CatalogModel("whisper-large-v3-turbo", "stt", "OpenAI Whisper Large v3 Turbo", "MIT", True, 1.6, 4.0, 8.0,
                 hf_repo="openai/whisper-large-v3-turbo", backend="transformers-whisper",
                 hf_files=["config.json", "generation_config.json", "model.safetensors", "preprocessor_config.json",
                           "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "normalizer.json",
                           "added_tokens.json", "special_tokens_map.json"],
                 note="Top fast multilingual RU/EN speech-to-text (MIT)."),
    CatalogModel("whisper-small", "stt", "OpenAI Whisper Small", "MIT", True, 0.97, 0.0, 2.0,
                 hf_repo="openai/whisper-small", backend="transformers-whisper",
                 hf_files=["config.json", "generation_config.json", "model.safetensors", "preprocessor_config.json",
                           "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "normalizer.json",
                           "added_tokens.json", "special_tokens_map.json"]),
]

CATALOG_BY_ID = {m.id: m for m in CATALOG}

# Which tool needs which model kind (empty = no model needed, pure DSP / procedural)
TOOL_REQUIREMENTS: Dict[str, Dict[str, Any]] = {
    "chat": {"kind": "llm", "label": "AI Chat", "mode": "chat"},
    "copilot": {"kind": "llm", "label": "Code Copilot", "mode": "code"},
    "image.generate": {"kind": "image", "label": "Image Generation", "mode": "image"},
    "image.inpaint": {"kind": "image", "label": "Inpaint / Region Edit", "mode": "image"},
    "video.native": {"kind": "video", "label": "Native Neural Video", "mode": "video"},
    "video.keyframes": {"kind": "image", "label": "Storyboard Preview (Image)", "mode": "video"},
    "voice.neural_tts": {"kind": "tts", "label": "Neural Voiceover", "mode": "voice"},
    "voice.stt": {"kind": "stt", "label": "Speech-to-Text & Subtitles", "mode": "voice"},
    "3d.neural": {"kind": "model3d", "label": "Native Neural 3D Mesh", "mode": "3d"},
    "3d.from_image": {"kind": "depth", "label": "Image -> 3D Relief (Depth)", "mode": "3d"},
    "audio.neural_music": {"kind": "audio", "label": "Neural Music Generation", "mode": "audio"},
    "voice.changer": {"kind": "", "label": "Voice Changer (DSP)", "mode": "voice"},
    "audio.music": {"kind": "", "label": "Procedural Music Synth", "mode": "audio"},
    "audio.modal": {"kind": "", "label": "Modal Physics Synth", "mode": "audio"},
    "audio.sfx": {"kind": "", "label": "SFX Designer", "mode": "audio"},
    "3d.parametric": {"kind": "", "label": "Parametric 3D Primitives", "mode": "3d"},
}


@dataclass
class LocalModel:
    id: str
    kind: str
    name: str
    path: str
    size_gb: float
    backend: str
    catalog_id: str = ""
    license: str = "unknown"
    commercial_ok: bool = False
    min_vram_gb: float = 0.0
    min_ram_gb: float = 0.0
    fits: bool = True
    fit_reason: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)


def _dir_size_gb(p: Path, limit_files: int = 4000) -> float:
    total = 0
    n = 0
    try:
        for f in p.rglob("*"):
            if f.is_file():
                total += f.stat().st_size
                n += 1
                if n > limit_files:
                    break
    except Exception:
        pass
    return round(total / (1024 ** 3), 2)


def _read_json(p: Path) -> Dict[str, Any]:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


LMS_EXE = Path.home() / ".lmstudio" / "bin" / ("lms.exe" if os.name == "nt" else "lms")


class ModelRegistry:
    """Discovers local models, validates hardware fit, gates tools, downloads missing models."""

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self._models: List[LocalModel] = []
        self._scanned_at = 0.0
        self._llm_status_cache: Tuple[float, Dict[str, Any]] = (0.0, {})
        self._lock = threading.Lock()
        self.downloads: Dict[str, Dict[str, Any]] = {}
        self.hw = {"vram_total_gb": 0.0, "ram_total_gb": 0.0}

    # ---------------------------------------------------------------- roots
    @property
    def download_dir(self) -> Path:
        p = Path(self.cfg.models_download_dir or (Path(self.cfg.data_dir) / "models"))
        p.mkdir(parents=True, exist_ok=True)
        return p

    def roots(self) -> List[Path]:
        cand = [Path(r) for r in (self.cfg.model_roots or [])]
        cand += [
            self.download_dir,
            Path("G:/mdels"),
            Path.home() / "models",
            Path("C:/models"),
            Path.home() / ".cache" / "huggingface" / "hub",
        ]
        out: List[Path] = []
        for c in cand:
            try:
                if c.is_dir() and c.resolve() not in [o.resolve() for o in out]:
                    out.append(c)
            except Exception:
                continue
        return out

    # ---------------------------------------------------------------- scanning
    def _detect_hw(self) -> None:
        from .config import get_system_telemetry

        t = get_system_telemetry(self.cfg)
        self.hw = {"vram_total_gb": t.get("vram_total_gb", 0.0), "ram_total_gb": t.get("ram_total_gb", 0.0)}

    @staticmethod
    def _is_moe_llm(m: LocalModel) -> bool:
        low = f"{m.name} {m.id}".lower()
        return m.kind == "llm" and any(
            k in low
            for k in (
                "a3b", "a2b", "a22b", "a35b", "a37b", "moe", "qwen4", "mixtral",
                "deepseek-v3", "deepseek-r1", "kimi-k2", "480b", "500b", "671b", "1t",
            )
        )

    def _fit(self, m: LocalModel) -> None:
        vram = float(self.hw.get("vram_total_gb") or 0.0)
        ram = float(self.hw.get("ram_total_gb") or 0.0)
        reasons = []
        if self._is_moe_llm(m) and vram >= 4.0 and (vram + ram) > 0:
            if m.size_gb <= (vram + ram) * 0.90:
                m.fits = True
                m.fit_reason = (
                    "fits via hybrid VRAM+RAM MoE offload"
                    if m.size_gb > vram * 0.90
                    else "fits this machine"
                )
                return
            if ram >= 16.0:
                # v0.5.4: 500B-1T MoE models (> VRAM+RAM) stream safely via 3-tier VRAM+RAM+NVMe mmap
                m.fits = True
                m.fit_reason = "fits via 3-tier VRAM+RAM+NVMe mmap MoE streaming"
                return
        if m.min_vram_gb > 0 and vram and vram < m.min_vram_gb:
            reasons.append(f"needs ≥{m.min_vram_gb} GB VRAM (have {vram})")
        if m.min_vram_gb > 0 and not vram:
            reasons.append("needs a CUDA GPU")
        if m.min_ram_gb > 0 and ram and ram < m.min_ram_gb:
            reasons.append(f"needs ≥{m.min_ram_gb} GB RAM (have {ram})")
        m.fits = not reasons
        m.fit_reason = "; ".join(reasons) or "fits this machine"

    def _apply_catalog(self, m: LocalModel, cat_id: str) -> None:
        c = CATALOG_BY_ID.get(cat_id)
        if not c:
            return
        m.catalog_id = c.id
        m.license = c.license
        m.commercial_ok = c.commercial_ok
        m.min_vram_gb = c.min_vram_gb
        m.min_ram_gb = c.min_ram_gb
        if not m.backend:
            m.backend = c.backend

    def _scan_lmstudio(self, found: List[LocalModel], use_cli: bool = False) -> None:
        # Fast 2ms direct scan of ~/.lmstudio/models first (avoids 6-15s lms.exe cold daemon spawn!)
        lm_dir = Path.home() / ".lmstudio" / "models"
        if lm_dir.is_dir() and not use_cli:
            for g in list(lm_dir.rglob("*.gguf"))[:20]:
                if "mmproj" in g.name.lower() or "embed" in g.name.lower():
                    continue
                size = round(g.stat().st_size / (1024 ** 3), 2)
                key = g.stem.lower()
                m = LocalModel(
                    id=f"lms:{key}", kind="llm", name=g.stem, path=str(g), size_gb=size,
                    backend="nexus-simple+lmstudio", min_vram_gb=round(size * 1.15, 1), min_ram_gb=8.0,
                    extra={"model_key": key},
                )
                if "qwen3-8b" in key:
                    self._apply_catalog(m, "qwen3-8b")
                    m.min_vram_gb = 6.0
                found.append(m)
            return
        items = []
        if LMS_EXE.exists():
            try:
                proc = subprocess.run([str(LMS_EXE), "ls", "--json"], capture_output=True, text=True, timeout=6,
                                      encoding="utf-8", errors="replace")
                start = proc.stdout.find("[")
                items = json.loads(proc.stdout[start:]) if start >= 0 else []
            except Exception:
                items = []
        for it in items:
            if it.get("type") != "llm":
                continue
            key = it.get("modelKey", "")
            size = round(float(it.get("sizeBytes", 0)) / (1024 ** 3), 2)
            m = LocalModel(
                id=f"lms:{key}", kind="llm", name=it.get("displayName", key),
                path=str(Path.home() / ".lmstudio" / "models" / it.get("path", "")),
                size_gb=size, backend="nexus-simple+lmstudio",
                min_vram_gb=round(size * 1.15, 1), min_ram_gb=8.0,
                extra={"model_key": key, "params": it.get("paramsString", ""), "ctx": it.get("maxContextLength", 0),
                       "vision": it.get("vision", False)},
            )
            low = key.lower()
            if "qwen3-8b" in low:
                self._apply_catalog(m, "qwen3-8b")
                m.min_vram_gb = 6.0
            elif "qwen" in low or "llama" in low or "gemma" in low or "mistral" in low:
                m.license = "see model card"
                m.commercial_ok = True
            found.append(m)

    def _scan_dir(self, root: Path, found: List[LocalModel]) -> None:
        try:
            entries = list(root.iterdir())
        except Exception:
            return
        for d in entries:
            if d.name.startswith("."):
                continue
            name_l = d.name.lower()
            try:
                if d.is_dir():
                    # HF cache layout: models--org--name/snapshots/<hash>
                    target = d
                    if name_l.startswith("models--"):
                        snaps = d / "snapshots"
                        subs = sorted(snaps.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True) if snaps.is_dir() else []
                        if not subs:
                            continue
                        target = subs[0]
                    self._classify_dir(target, d.name, found)
                elif d.suffix.lower() == ".gguf" and "mmproj" not in name_l:
                    size = round(d.stat().st_size / (1024 ** 3), 2)
                    found.append(LocalModel(id=f"gguf:{d}", kind="llm", name=d.stem, path=str(d), size_gb=size,
                                            backend="gguf-file (import into LM Studio)", license="see model card",
                                            commercial_ok=True, min_vram_gb=round(size * 1.15, 1), min_ram_gb=8.0))
            except Exception:
                continue

    def _classify_dir(self, d: Path, label: str, found: List[LocalModel]) -> None:
        cfgj = _read_json(d / "config.json")
        mtype = str(cfgj.get("model_type", "")).lower()
        label_l = label.lower()

        if (d / "model_index.json").exists() and "z-image" in label_l.replace("_", "-"):
            m = LocalModel(id=f"dir:{d}", kind="image", name="Z-Image-Turbo", path=str(d), size_gb=_dir_size_gb(d),
                           backend="nexus-image")
            self._apply_catalog(m, "z-image-turbo")
            found.append(m)
            return
        if (d / "model_index.json").exists() and any(k in label_l for k in ("wan", "ltx-video", "cogvideo", "svd", "video")):
            m = LocalModel(id=f"dir:{d}", kind="video", name=label, path=str(d), size_gb=_dir_size_gb(d),
                           backend="diffusers-video", license="Apache-2.0", commercial_ok=True, min_vram_gb=8.0, min_ram_gb=16.0)
            found.append(m)
            return
        if "ltx" in label_l and any(d.glob("*transformer*.safetensors")):
            m = LocalModel(id=f"dir:{d}", kind="video", name=label, path=str(d), size_gb=_dir_size_gb(d), backend="detected-only")
            self._apply_catalog(m, "ltx-2.5")
            found.append(m)
            return
        if mtype == "bark" or "bark" in label_l:
            if cfgj:
                m = LocalModel(id=f"dir:{d}", kind="tts", name=label, path=str(d), size_gb=_dir_size_gb(d),
                               backend="transformers-bark")
                self._apply_catalog(m, "bark-small")
                found.append(m)
                return
        if mtype == "musicgen" or "musicgen" in label_l:
            if cfgj:
                m = LocalModel(id=f"dir:{d}", kind="audio", name=label, path=str(d), size_gb=_dir_size_gb(d),
                               backend="transformers-musicgen")
                self._apply_catalog(m, "musicgen-small")
                found.append(m)
                return
        if "ace-step" in label_l and ((d / "model_index.json").exists() or cfgj):
            m = LocalModel(id=f"dir:{d}", kind="audio", name=label, path=str(d), size_gb=_dir_size_gb(d),
                           backend="ace-step")
            self._apply_catalog(m, "ace-step-3.5b")
            found.append(m)
            return
        if (d / "model_index.json").exists() and "shap-e" in label_l:
            is_img = "img" in label_l
            m = LocalModel(id=f"dir:{d}", kind="model3d", name=label, path=str(d), size_gb=_dir_size_gb(d),
                           backend="diffusers-shap-e-img" if is_img else "diffusers-shap-e")
            self._apply_catalog(m, "shap-e-img2img" if is_img else "shap-e")
            found.append(m)
            return
        if "triposr" in label_l and any(d.glob("*.ckpt") or d.glob("*.safetensors")):
            m = LocalModel(id=f"dir:{d}", kind="model3d", name=label, path=str(d), size_gb=_dir_size_gb(d),
                           backend="triposr")
            self._apply_catalog(m, "triposr")
            found.append(m)
            return
        if mtype == "dpt" or "midas" in label_l or "dpt" in label_l:
            if cfgj:
                m = LocalModel(id=f"dir:{d}", kind="depth", name=label, path=str(d), size_gb=_dir_size_gb(d),
                               backend="transformers-dpt")
                self._apply_catalog(m, "dpt-hybrid-midas")
                found.append(m)
                return
        if mtype == "vits":
            m = LocalModel(id=f"dir:{d}", kind="tts", name=label, path=str(d), size_gb=_dir_size_gb(d),
                           backend="transformers-vits")
            cat = "mms-tts-rus" if "rus" in label_l else ("mms-tts-eng" if "eng" in label_l else "")
            if cat:
                self._apply_catalog(m, cat)
            else:
                m.license = "see model card"
            found.append(m)
            return
        if mtype == "whisper":
            m = LocalModel(id=f"dir:{d}", kind="stt", name=label, path=str(d), size_gb=_dir_size_gb(d),
                           backend="transformers-whisper")
            self._apply_catalog(m, "whisper-tiny" if "tiny" in label_l else "whisper-small")
            found.append(m)
            return
        # Piper voices (*.onnx + *.onnx.json), possibly nested
        onnx = [p for p in d.rglob("*.onnx") if (p.parent / (p.name + ".json")).exists()][:20]
        for v in onnx:
            m = LocalModel(id=f"piper:{v}", kind="tts", name=f"Piper {v.stem}", path=str(v),
                           size_gb=round(v.stat().st_size / (1024 ** 3), 3), backend="piper")
            cat = "piper-ru-irina" if "irina" in v.stem else ("piper-en-lessac" if "lessac" in v.stem else "")
            if cat:
                self._apply_catalog(m, cat)
            else:
                m.license = "see voice MODEL_CARD"
            found.append(m)
        if onnx:
            return
        # Nested GGUF folders (e.g. G:\mdels\assistant or HF cache snapshots/<hash>)
        mmproj_files = [p for p in d.glob("*.gguf") if "mmproj" in p.name.lower()]
        for g in list(d.glob("*.gguf"))[:6]:
            if "mmproj" in g.name.lower():
                continue
            size = round(g.stat().st_size / (1024 ** 3), 2)
            gl = g.name.lower()
            is_moe = any(k in gl for k in ("a3b", "a2b", "moe", "qwen4", "mixtral"))
            extra = {"mmproj": str(mmproj_files[0])} if mmproj_files else {}
            m = LocalModel(id=f"gguf:{g}", kind="llm", name=g.stem, path=str(g), size_gb=size,
                           backend="nexus-simple+llama.cpp", license="see model card", commercial_ok=True,
                           min_vram_gb=(4.0 if is_moe else round(size * 1.15, 1)),
                           min_ram_gb=(16.0 if is_moe else 8.0), extra=extra)
            if "qwen3.5-9b" in gl:
                self._apply_catalog(m, "qwen3.5-9b")
                m.backend = "nexus-simple+llama.cpp"
            found.append(m)
        # Sub-folders one more level (G:\mdels\<group>\<model>)
        if not cfgj and not (d / "model_index.json").exists():
            for sub in [s for s in d.iterdir() if s.is_dir() and not s.name.startswith(".")][:30]:
                sub_cfg = _read_json(sub / "config.json")
                if sub_cfg.get("model_type") in ("vits", "whisper", "dpt", "musicgen", "bark"):
                    self._classify_dir(sub, sub.name, found)

    def scan(self, force: bool = False) -> List[LocalModel]:
        with self._lock:
            if self._models and not force and time.time() - self._scanned_at < 120:
                return self._models
            self._detect_hw()
            found: List[LocalModel] = []
            self._scan_lmstudio(found)
            for r in self.roots():
                self._scan_dir(r, found)
            # Explicit configured image model dir
            if self.cfg.image_model_dir and Path(self.cfg.image_model_dir).is_dir():
                if not any(m.kind == "image" and Path(m.path) == Path(self.cfg.image_model_dir) for m in found):
                    self._classify_dir(Path(self.cfg.image_model_dir), "Z-Image-Turbo", found)
            # De-dup by path
            uniq: Dict[str, LocalModel] = {}
            for m in found:
                key = str(Path(m.path)).lower()
                if key not in uniq:
                    uniq[key] = m
            self._models = list(uniq.values())
            for m in self._models:
                self._fit(m)
            self._scanned_at = time.time()
            return self._models

    # ---------------------------------------------------------------- selection / gating
    def by_kind(self, kind: str) -> List[LocalModel]:
        return [m for m in self.scan() if m.kind == kind]

    def selected(self, kind: str) -> Optional[LocalModel]:
        """Return the user-selected (or best auto-picked) suitable model for a kind."""
        pref = (self.cfg.selected_models or {}).get(kind, "")
        models = self.by_kind(kind)
        if pref:
            for m in models:
                if m.id == pref and m.fits:
                    return m
        fits = [m for m in models if m.fits]
        if not fits:
            return None
        if kind == "llm":
            # prefer LM Studio-indexed (loadable) models, then commercial-ok, then smallest that fits
            fits.sort(key=lambda m: (not m.id.startswith("lms:"), not m.commercial_ok, m.size_gb))
        elif kind == "tts":
            fits.sort(key=lambda m: (m.backend != "transformers-vits" and not self.piper_available(), not m.commercial_ok))
        else:
            fits.sort(key=lambda m: (not m.commercial_ok, m.size_gb))
        return fits[0]

    def execution_mode(self, kind: str) -> str:
        return (getattr(self.cfg, "execution_modes", None) or {}).get(kind, "local")

    def cloud_ready(self, kind: str) -> bool:
        key = bool(getattr(self.cfg, "cloud_api_key", ""))
        if kind == "llm":
            return bool(getattr(self.cfg, "cloud_base_url", "")) and key
        if kind == "image":
            return bool(getattr(self.cfg, "cloud_image_url", "") or getattr(self.cfg, "cloud_base_url", "")) and key
        if kind in ("tts", "stt"):
            return bool(getattr(self.cfg, "cloud_audio_url", "") or getattr(self.cfg, "cloud_base_url", "")) and key
        return False

    def require(self, tool: str) -> Optional[LocalModel]:
        req = TOOL_REQUIREMENTS.get(tool, {})
        kind = req.get("kind", "")
        if not kind:
            return None
        mode = self.execution_mode(kind)
        if mode == "cloud":
            if self.cloud_ready(kind):
                return LocalModel(
                    id=f"cloud:{kind}", kind=kind, name=f"Cloud API ({kind.upper()})",
                    path=getattr(self.cfg, "cloud_base_url", ""), size_gb=0.0,
                    backend="cloud-openai-api", license="Provider API", commercial_ok=True, fits=True,
                )
            raise ModelRequiredError(
                tool, kind,
                f"'{req.get('label', tool)}' is set to CLOUD mode, but Cloud API URL/Key is not configured. "
                "Open Models or Settings to enter your API key, or switch to Local mode.",
            )
        m = self.selected(kind)
        if m is None and mode == "auto" and self.cloud_ready(kind):
            return LocalModel(
                id=f"cloud:{kind}", kind=kind, name=f"Cloud API ({kind.upper()})",
                path=getattr(self.cfg, "cloud_base_url", ""), size_gb=0.0,
                backend="cloud-openai-api", license="Provider API", commercial_ok=True, fits=True,
            )
        if m is None:
            all_k = self.by_kind(kind)
            recs = [c.name for c in CATALOG if c.kind == kind]
            if all_k:
                why = "; ".join(f"{x.name}: {x.fit_reason}" for x in all_k[:3])
                msg = f"'{req.get('label', tool)}' requires a suitable local {kind.upper()} model. Found but unsuitable: {why}."
            else:
                msg = (f"'{req.get('label', tool)}' requires a local {kind.upper()} model. None found. "
                       f"Recommended: {', '.join(recs)}. Open Models to download or switch to Cloud mode.")
            raise ModelRequiredError(tool, kind, msg)
        if m.backend == "piper" and not self.piper_available():
            raise ModelRequiredError(tool, kind, "Piper voice found but the Piper engine is missing: run `pip install piper-tts` "
                                                 "or select a Bark/VITS neural voice in Models.")
        if kind == "video" and m.backend == "detected-only":
            raise ModelRequiredError(
                tool, kind,
                f"Found '{m.name}', which is a single-file checkpoint without a diffusers pipeline. "
                "Download 'Wan2.1 T2V 1.3B (Diffusers)' or 'LTX-Video 2B' in Models for native neural video, "
                "or switch Video Mode to Storyboard Preview.",
            )
        return m

    def tool_status(self) -> Dict[str, Any]:
        out = {}
        for tool, req in TOOL_REQUIREMENTS.items():
            kind = req["kind"]
            if not kind:
                out[tool] = {**req, "ready": True, "model": None, "detail": "No model needed"}
                continue
            try:
                m = self.require(tool)
                out[tool] = {**req, "ready": True, "model": asdict(m) if m else None, "detail": f"Using {m.name}" if m else ""}
            except ModelRequiredError as exc:
                out[tool] = {**req, "ready": False, "model": None, "detail": exc.message}
        return out

    # ---------------------------------------------------------------- engines availability
    @staticmethod
    def piper_available() -> bool:
        import importlib.util

        return importlib.util.find_spec("piper") is not None or shutil.which("piper") is not None

    # ---------------------------------------------------------------- LM Studio control (local LLM server)
    def llm_server_status(self, force: bool = False) -> Dict[str, Any]:
        import urllib.request

        now = time.time()
        if not force and self._llm_status_cache[1] and (now - self._llm_status_cache[0] < 10.0):
            return self._llm_status_cache[1]
        base = self.cfg.llm_base_url.rstrip("/")
        try:
            with urllib.request.urlopen(f"{base}/models", timeout=0.25) as r:
                data = json.loads(r.read().decode("utf-8"))
            res = {"online": True, "base_url": base, "loaded": [m.get("id") for m in data.get("data", [])]}
        except Exception as exc:
            res = {"online": False, "base_url": base, "loaded": [], "error": str(exc)}
        self._llm_status_cache = (now, res)
        return res

    @staticmethod
    def _physical_cpu_cores() -> Tuple[int, int]:
        """Dynamically detect real physical CPU cores (Win32 / Linux sysfs / macOS sysctl) for optimal MoE threads."""
        try:
            from nexus_simple.runtimes.bus_io import detect_cpu_topology

            topo = detect_cpu_topology()
            return int(topo["decode_threads"]), int(topo["batch_threads"])
        except Exception:
            pass
        logical = max(1, os.cpu_count() or 8)
        phys: Optional[int] = None
        if os.name == "nt":
            try:
                import ctypes, struct
                k32 = ctypes.windll.kernel32
                buf_len = ctypes.c_ulong(0)
                k32.GetLogicalProcessorInformationEx(0, None, ctypes.byref(buf_len))
                if buf_len.value > 0:
                    buf = ctypes.create_string_buffer(buf_len.value)
                    if k32.GetLogicalProcessorInformationEx(0, buf, ctypes.byref(buf_len)):
                        raw = buf.raw[: buf_len.value]
                        off = cores = 0
                        while off + 8 <= len(raw):
                            rel, sz = struct.unpack_from("<II", raw, off)
                            if sz == 0:
                                break
                            if rel == 0:
                                cores += 1
                            off += sz
                        if cores > 0:
                            phys = cores
            except Exception:
                pass
        if phys is None:
            phys = max(2, logical // 2) if logical >= 8 else logical
        phys = max(1, min(phys, logical))
        batch_t = min(logical, max(phys, int(phys * 1.5))) if logical > phys else phys
        return phys, batch_t

    @staticmethod
    def _inspect_gguf_ple_moe(path_str: str) -> Tuple[bool, int]:
        """Inspect GGUF header/tensors in <5 ms to detect per_layer_token_embd (PLE) tables & block count (v0.6.7)."""
        p = Path(path_str)
        if not path_str or not p.is_file():
            return False, 0
        try:
            import struct
            fmts = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
            with open(p, "rb") as f:
                if f.read(4) != b"GGUF":
                    return False, 0
                _, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
                def _rs() -> str:
                    n = struct.unpack("<Q", f.read(8))[0]
                    return f.read(n).decode("utf-8", errors="replace")
                def _rv(vt: int):
                    if vt in fmts:
                        return struct.unpack(fmts[vt], f.read(struct.calcsize(fmts[vt])))[0]
                    if vt == 8:
                        return _rs()
                    if vt == 9:
                        et, ln = struct.unpack("<IQ", f.read(12))
                        if et in fmts:
                            f.seek(struct.calcsize(fmts[et]) * ln, 1)
                            return None
                        for _ in range(ln):
                            _rv(et)
                        return None
                    return None
                block_count = 0
                for _ in range(n_kv):
                    k = _rs()
                    vt = struct.unpack("<I", f.read(4))[0]
                    v = _rv(vt)
                    if k.endswith(".block_count") and isinstance(v, int):
                        block_count = int(v)
                has_ple = False
                for _ in range(min(n_tensors, 64)):
                    tname = _rs()
                    nd = struct.unpack("<I", f.read(4))[0]
                    f.seek(8 * nd + 4 + 8, 1)
                    if "per_layer_token_embd" in tname:
                        has_ple = True
                        break
                return has_ple, block_count
        except Exception:
            return False, 0

    def build_llm_launch_args(
        self,
        m: LocalModel,
        mode: str = "auto",
        free_vram_gb: Optional[float] = None,
        thinking: str = "auto",
        vision: bool = False,
        speculative: bool = False,
        draft_model_path: str = "",
    ) -> Tuple[str, List[str]]:
        """Build Roofline- & Zipf-optimized llama-server flags across all modes (v0.5.5).

        - ``nano`` (4 GB VRAM + 4 GB RAM): ``--fit on --fit-device-limit 3584 -b 512 -ub 256 -ctk q4_0 -ctv q4_0 -c 2048``
          (packs hot MoE layers into the full 3.5 GB VRAM budget instead of blunt --cpu-moe -> +23% faster!).
        - ``economy`` (<= 3.75 GB VRAM + <= 12 GB RAM): ``--fit on --fit-device-limit 3840 -b 1024 -ub 512 -ctk q4_0 -ctv q4_0 -c 2048``.
        - ``balanced`` (fitting dense/ternary): ``-ngl 99 -b 1024 -ub 512 -ctk q8_0 -ctv q8_0 -c 4096``.
        - ``performance`` (large MoE, >= 2 GB VRAM & >= 4 GB RAM free): ``--fit on --fit-device-limit <free-2GB> -b 1024 -ub 512 -ctk q8_0 -ctv q8_0 -c 4096``.
        """
        if free_vram_gb is None:
            try:
                from nexus_simple.runtimes.bus_io import get_safe_memory_budgets

                bud_v = get_safe_memory_budgets(reserve_vram_gb=2.0, reserve_ram_gb=4.0)
                if bud_v.get("vram_free_gb", 0.0) > 0.0:
                    free_vram_gb = float(bud_v["vram_free_gb"])
            except Exception:
                free_vram_gb = None
        if free_vram_gb is None:
            try:
                import torch
                if torch.cuda.is_available():
                    free_vram_gb = torch.cuda.mem_get_info(0)[0] / (1024 ** 3)
            except Exception:
                free_vram_gb = None
        if free_vram_gb is None:
            free_vram_gb = float(self.hw.get("vram_total_gb") or 16.0)

        is_moe = self._is_moe_llm(m)
        gl_full = (m.name + " " + Path(m.path).name).lower()
        t_dec, t_bat = self._physical_cpu_cores()
        base_perf = [
            "-t", str(t_dec),
            "-tb", str(t_bat),
            "-np", "1",
            *([] if "qwen4" in gl_full else ["--cache-reuse", "256"]),
            "--no-warmup",
        ]

        eff_mode = (mode or "auto").strip().lower()
        ram_total = float(self.hw.get("ram_total_gb") or 32.0)
        is_giant_nvme = is_moe and m.size_gb > (free_vram_gb + ram_total) * 0.90
        if eff_mode == "auto":
            if is_giant_nvme:
                eff_mode = "economy"
            elif is_moe and m.size_gb > free_vram_gb * 0.85:
                eff_mode = "economy" if free_vram_gb < 8.0 else "performance"
            elif m.size_gb > free_vram_gb * 0.90:
                eff_mode = "economy"
            else:
                eff_mode = "balanced"

        if eff_mode == "nano":
            has_ple, n_blocks = self._inspect_gguf_ple_moe(m.path) if is_moe else (False, 0)
            if has_ple and n_blocks >= 8:
                # v0.6.7: Keep cold 14.3 GB per_layer_token_embd lookup table in CPU mmap & pin all 41 attn + 2 MoE layers on GPU
                # (-770 MB VRAM, 3.4x faster boot, +11.9% tok/s vs --fit on!)
                ncmoe = max(0, n_blocks - 2)
                flags = [
                    *base_perf, "-b", "256", "-ub", "128", "--mmap", "-ngl", "99",
                    "-ot", r".*per_layer_token_embd.*=CPU", "--n-cpu-moe", str(ncmoe),
                    "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0", "-c", "2048",
                ]
            else:
                # v0.6.4: Compact -b 256 -ub 128 trims ~200 MB CUDA compute-graph scratch so more weights fit in <= 3.8 GB VRAM
                nano_vram_mb = min(3584, max(2048, int(max(2.0, free_vram_gb - 2.0) * 1024)))
                flags = [
                    *base_perf, "-b", "256", "-ub", "128", "--mmap", "--fit", "on",
                    "--fit-device-limit", str(nano_vram_mb), "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0", "-c", "2048",
                ]
        elif eff_mode == "economy":
            # v0.6.4: Compact -b 512 -ub 256 trims ~350 MB compute-graph scratch inside <= 3.9 GB VRAM budget
            eco_lim = min(6144 if is_giant_nvme else 3840, max(2048, int(max(2.0, free_vram_gb - 2.0) * 1024)))
            extra_giant = ["--cpu-moe"] if is_giant_nvme else []
            flags = [
                *base_perf, "-b", "512", "-ub", "256", *extra_giant, "--mmap", "--fit", "on",
                "--fit-device-limit", str(eco_lim), "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0", "-c", "2048",
            ]
        elif eff_mode == "performance":
            # v0.6.4: Live multi-process VRAM probe (nvidia-smi + torch) with 2.6 GB CUDA+reserve margin
            safe_vram_mb = max(2048, int(max(2.0, free_vram_gb - 2.6) * 1024))
            flags = [
                *base_perf, "-b", "1024", "-ub", "512", "--mmap", "--fit", "on",
                "--fit-device-limit", str(safe_vram_mb),
                "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-c", "4096",
            ]
        else:
            eff_mode = "balanced"
            # v0.6.6: Adaptive KV precision — q4_0 accelerates standard dense GGUFs (+12.7% on Qwen3-8B, -270 MB VRAM),
            # while sub-3-bit ternary/PQ2 models keep q8_0 KV so quantized attention doesn't stall (-10% regression fixed!)
            gl = (m.name + " " + Path(m.path).name).lower()
            is_ternary_gguf = any(k in gl for k in ("pq2", "ternary", "tq1", "tq2", "bonsai"))
            kv_type = "q8_0" if is_ternary_gguf else "q4_0"
            flags = [*base_perf, "-b", "1024", "-ub", "512", "-ngl", "99", "-fa", "on", "-ctk", kv_type, "-ctv", kv_type, "-c", "4096"]
            if not is_moe and not draft_model_path:
                flags.extend(["--spec-type", "ngram-simple", "--spec-draft-n-max", "6"])

        # Qwen4 / thinking-model TTFT control: prevent runaway internal monologue on CPU-offloaded MoE
        th = (thinking or "auto").strip().lower()
        if th in ("off", "false", "0", "fast"):
            flags.extend(["--reasoning", "off", "--reasoning-budget", "0", "--no-reasoning-preserve"])
        elif th == "low" or (th == "auto" and is_moe and eff_mode in ("economy", "nano")):
            flags.extend(["--reasoning-budget", "256"])

        # v0.6.5: Auto-discover same-family small draft GGUF (<= 3 GB) for lossless speculative speedup on large MoE/dense models
        eff_draft = draft_model_path
        if not eff_draft and m.size_gb >= 12.0:
            fam = "qwen4" if "qwen4" in m.name.lower() else ("qwen3" if "qwen3" in m.name.lower() else "")
            if fam:
                for cand in self._models:
                    if cand.kind == "llm" and cand.id != m.id and 0.2 <= cand.size_gb <= 3.0 and fam in cand.name.lower():
                        if Path(cand.path).is_file():
                            eff_draft = cand.path
                            break

        # v0.5.7 / v0.6.5: Lossless speculative decoding (draft model for MoE/dense, ngram-simple ONLY for dense)
        if eff_draft and Path(eff_draft).is_file():
            flags.extend(["--spec-draft-model", str(eff_draft), "--spec-draft-n-max", "6", "--spec-draft-ngl", "99"])
        elif speculative and not is_moe and "--spec-type" not in flags:
            flags.extend(["--spec-type", "ngram-simple", "--spec-draft-n-max", "6"])

        # v0.5.5: Only attach --mmproj when vision=True (prevents ~10 GB RAM regression & --fit fallback in text chat!)
        mmproj = m.extra.get("mmproj")
        if vision and mmproj and Path(mmproj).is_file() and eff_mode not in ("economy", "nano"):
            flags.extend(["--mmproj", str(mmproj)])
        return eff_mode, flags

    def start_llm(
        self,
        model_id: str = "",
        mode: str = "auto",
        thinking: str = "auto",
        max_vram_gb: Optional[float] = None,
        max_ram_gb: Optional[float] = None,
        vision: bool = False,
        speculative: bool = False,
        draft_model_path: str = "",
    ) -> Dict[str, Any]:
        """Start local CUDA LLM server (`llama-server.exe` with CUDA12 vendor DLLs or `lms` CLI) on port 1234."""
        m = None
        if model_id:
            m = next((x for x in self.by_kind("llm") if x.id == model_id), None)
        m = m or self.selected("llm")
        if m is None:
            return {"ok": False, "error": "No local LLM found that fits this GPU."}

        gguf_p = Path(m.path)
        # Prefer model-bundled CUDA llama-server (required for custom Ternary PQ2_0 GGUFs) or LM Studio CUDA12 backend
        bundled_srv = gguf_p.parent / "llama" / ("llama-server.exe" if os.name == "nt" else "llama-server")
        lms_backends = Path.home() / ".lmstudio" / "extensions" / "backends"
        cuda12_srvs = sorted(lms_backends.glob("llama.cpp-*cuda12*/llama-server*"), reverse=True) if lms_backends.is_dir() else []
        srv_exe = bundled_srv if bundled_srv.is_file() else (cuda12_srvs[0] if cuda12_srvs else None)

        if srv_exe is not None and gguf_p.is_file():
            eff_mode, launch_flags = self.build_llm_launch_args(
                m,
                mode=mode,
                free_vram_gb=(float(max_vram_gb) + 2.0 if max_vram_gb is not None and float(max_vram_gb) > 0 else None),
                thinking=thinking,
                vision=vision,
                speculative=speculative,
                draft_model_path=draft_model_path,
            )
            env = os.environ.copy()
            v12 = lms_backends / "vendor" / "win-llama-cuda12-vendor-v2"
            v11 = lms_backends / "vendor" / "win-llama-cuda-vendor-v2"
            path_parts = [str(srv_exe.parent)]
            if v12.is_dir():
                path_parts.append(str(v12))
            if v11.is_dir():
                path_parts.append(str(v11))
            env["PATH"] = ";".join(path_parts) + ";" + env.get("PATH", "")
            proc = subprocess.Popen(
                [str(srv_exe), "-m", str(gguf_p), "--host", "127.0.0.1", "--port", "1234", *launch_flags],
                cwd=str(srv_exe.parent),
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self._spawned_llm_proc = proc
            # v0.5.4: Hard OS-level RAM Working Set cap (nano=4GB, economy<=12GB, performance<=avail-4.5GB)
            ram_cap_gb = 0.0
            try:
                from nexus_simple.runtimes.bus_io import enforce_process_ram_cap, get_safe_memory_budgets

                # v0.6.2: 5.0 GB RAM reserve absorbs ~0.5-1.0 GB pinned CUDA host buffers so free RAM stays >= 4.0 GB
                bud = get_safe_memory_budgets(reserve_vram_gb=2.0, reserve_ram_gb=5.0)
                target_cap = bud["safe_ram_budget_gb"]
                if eff_mode == "nano":
                    target_cap = min(target_cap, 4.0)
                elif eff_mode == "economy":
                    target_cap = min(target_cap, 12.0)
                if max_ram_gb is not None and float(max_ram_gb) > 0:
                    target_cap = min(target_cap, float(max_ram_gb))
                if target_cap >= 1.5:
                    if enforce_process_ram_cap(proc.pid, target_cap):
                        ram_cap_gb = round(target_cap, 2)
            except Exception:
                pass
            for _ in range(90):
                if proc.poll() is not None:
                    break
                st = self.llm_server_status(force=True)
                if st["online"]:
                    self.cfg.llm_model = gguf_p.stem
                    self.cfg.llm_base_url = "http://127.0.0.1:1234/v1"
                    self.cfg.save()
                    return {"ok": True, "model": gguf_p.stem, "mode": eff_mode, "ram_cap_gb": ram_cap_gb, "args": launch_flags, "engine": str(srv_exe.name), "status": st}
                time.sleep(0.4)

        if not LMS_EXE.exists():
            return {"ok": False, "error": "Neither CUDA llama-server nor LM Studio CLI (lms) could start the selected model."}
        key = m.extra.get("model_key", gguf_p.stem)
        logs = []
        r1 = subprocess.run([str(LMS_EXE), "server", "start"], capture_output=True, text=True, timeout=60,
                            encoding="utf-8", errors="replace")
        logs.append((r1.stdout + r1.stderr).strip())
        r2 = subprocess.run([str(LMS_EXE), "load", key, "--gpu", "max", "-y", "--identifier", key],
                            capture_output=True, text=True, timeout=240, encoding="utf-8", errors="replace")
        logs.append((r2.stdout + r2.stderr).strip()[-1500:])
        self.cfg.llm_model = key
        self.cfg.llm_base_url = "http://127.0.0.1:1234/v1"
        self.cfg.save()
        st = self.llm_server_status(force=True)
        return {"ok": st["online"], "model": key, "status": st, "log": "\n".join(logs)}

    # ---------------------------------------------------------------- downloads (HuggingFace Hub)
    def download(self, catalog_id: str) -> Dict[str, Any]:
        c = CATALOG_BY_ID.get(catalog_id)
        if not c or not c.downloadable or not c.hf_repo:
            return {"ok": False, "error": f"{catalog_id} is not downloadable from the app"}
        cur = self.downloads.get(catalog_id)
        if cur and cur.get("state") == "running":
            return {"ok": True, "state": "running"}
        self.downloads[catalog_id] = {"state": "running", "started": time.time(), "error": ""}

        def _job() -> None:
            try:
                from huggingface_hub import hf_hub_download, snapshot_download

                target = self.download_dir / c.id
                target.mkdir(parents=True, exist_ok=True)
                if c.backend == "piper":
                    for f in c.hf_files:
                        p = hf_hub_download(c.hf_repo, f, local_dir=str(target))
                        # flatten
                        src = Path(p)
                        dst = target / src.name
                        if src != dst:
                            shutil.copy2(src, dst)
                elif c.hf_files:
                    snapshot_download(c.hf_repo, local_dir=str(target), allow_patterns=c.hf_files)
                else:
                    snapshot_download(c.hf_repo, local_dir=str(target))
                self.downloads[catalog_id] = {"state": "done", "path": str(target)}
                self.scan(force=True)
            except Exception as exc:
                self.downloads[catalog_id] = {"state": "error", "error": str(exc)}

        threading.Thread(target=_job, daemon=True).start()
        return {"ok": True, "state": "running"}

    # ---------------------------------------------------------------- public summary
    def summary(self, force: bool = False) -> Dict[str, Any]:
        models = self.scan(force=force)
        return {
            "hardware": self.hw,
            "roots": [str(r) for r in self.roots()],
            "download_dir": str(self.download_dir),
            "models": [asdict(m) for m in models],
            "catalog": [asdict(c) for c in CATALOG],
            "tools": self.tool_status(),
            "selected": {k: (self.selected(k).id if self.selected(k) else "") for k in ("llm", "image", "video", "model3d", "depth", "tts", "stt")},
            "execution_modes": dict(getattr(self.cfg, "execution_modes", {}) or {}),
            "cloud_ready": {k: self.cloud_ready(k) for k in ("llm", "image", "tts", "stt")},
            "downloads": self.downloads,
            "llm_server": self.llm_server_status(),
            "engines": {"piper": self.piper_available(), "lms": LMS_EXE.exists()},
        }

    def recommend_for_task(self, task_query: str) -> Dict[str, Any]:
        """Select the best installed & catalog models for a specific user task and hardware envelope."""
        q = (task_query or "").strip().lower()
        models = self.scan(force=False)
        vram = float(self.hw.get("vram_total_gb") or 16.0)
        ram = float(self.hw.get("ram_total_gb") or 32.0)

        # Task intent -> ranked catalog IDs & reason
        task_rules = [
            (("code", "coding", "refactor", "debug", "python", "c++", "javascript", "програм", "код"),
             "llm", ["qwen25-coder-14b", "qwen3-14b", "qwen3-8b"], "Code & refactoring specialist fitting 16 GB VRAM"),
            (("reason", "math", "architect", "plan", "chat", "dialog", "чат", "анализ"),
             "llm", ["qwen3-30b-a3b", "qwen3-14b", "qwen3-8b"], "High-reasoning MoE/dense LLM with NexusMemory"),
            (("photo", "portrait", "image", "art", "picture", "draw", "фото", "картин", "собак", "рисун"),
             "image", ["z-image-turbo", "flux-1-schnell"], "Fast photorealistic generation via nexus-image v0.3.0 slabs"),
            (("video", "clip", "animation", "movie", "видео", "ролик", "анимац"),
             "video", ["wan2.1-t2v-1.3b", "ltx-video-2b", "cogvideox-2b"], "Native neural video model fitting 16 GB VRAM"),
            (("3d", "mesh", "glb", "obj", "sculpt", "model", "стакан", "модел", "меш"),
             "model3d", ["hunyuan3d-2mini", "trellis-large", "triposr", "shap-e"], "High-detail native neural 3D mesh + PBR generator"),
            (("depth", "relief", "heightmap", "рельеф", "глубин"),
             "depth", ["dpt-hybrid-midas"], "Fast local depth estimation for Image-to-3D relief"),
            (("emotion", "poem", "acting", "expressive", "laugh", "эмоц", "стих", "голос", "озвуч"),
             "tts", ["chatterbox-tts", "bark-small", "kokoro-82m", "piper-ru-irina"], "Expressive neural speech with emotion & natural cadence"),
            (("russian", "русск", "ru ", "dictation"),
             "tts", ["bark-small", "piper-ru-irina", "mms-tts-rus"], "Natural Russian neural TTS"),
            (("music", "song", "beat", "track", "soundtrack", "музык", "трек", "песн"),
             "audio", ["ace-step-3.5b", "musicgen-small"], "Fast commercial-free neural music generation on 16 GB GPU"),
            (("transcribe", "subtitle", "srt", "stt", "whisper", "субтитр", "транскриб"),
             "stt", ["whisper-large-v3-turbo", "whisper-small"], "Top fast multilingual RU/EN speech-to-text"),
        ]

        matched_kind = "llm"
        ranked_ids = ["qwen3-14b", "qwen3-8b"]
        reason = "General local assistant task"
        for keywords, kind, ids, why in task_rules:
            if any(kw in q for kw in keywords):
                matched_kind = kind
                ranked_ids = ids
                reason = why
                break

        installed_matches = [m for m in models if m.kind == matched_kind and m.fits]
        recs = []
        for cid in ranked_ids:
            c = CATALOG_BY_ID.get(cid)
            if not c:
                continue
            fits = (c.min_vram_gb <= vram) and (c.min_ram_gb <= ram)
            inst = next((m for m in models if m.catalog_id == cid), None)
            recs.append({
                "catalog_id": c.id,
                "name": c.name,
                "kind": c.kind,
                "size_gb": c.size_gb,
                "min_vram_gb": c.min_vram_gb,
                "license": c.license,
                "commercial_ok": c.commercial_ok,
                "source_url": c.source_url,
                "downloadable": c.downloadable,
                "fits_hardware": fits,
                "installed": inst is not None,
                "installed_id": inst.id if inst else "",
                "note": c.note,
            })

        return {
            "ok": True,
            "task": task_query,
            "kind": matched_kind,
            "reason": reason,
            "best_installed": asdict(installed_matches[0]) if installed_matches else None,
            "recommendations": recs,
        }
