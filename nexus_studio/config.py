"""Persistent configuration, provider presets, and system telemetry for Nexus Code."""

from __future__ import annotations

import json
import os
import platform
import shutil
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List


def _default_sibling_paths() -> None:
    """Expose sibling nexus-simple / nexus-image repos only when not co-located in a unified repo."""
    repo_root = Path(__file__).resolve().parents[1]
    parent = repo_root.parent
    for sibling, pkg_dir in (("nexus-simple", "nexus_simple"), ("nexus-image", "nexus_image")):
        if (repo_root / pkg_dir).is_dir():
            continue
        cand = parent / sibling
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.append(str(cand))


_default_sibling_paths()


@dataclass
class StudioConfig:
    """Central runtime configuration for Nexus Code / Nexus Studio."""

    host: str = "127.0.0.1"
    port: int = 8765
    workspace_dir: str = field(default_factory=lambda: str(Path.cwd()))
    data_dir: str = field(
        default_factory=lambda: str(Path.home() / ".nexus_studio")
    )

    # Chat / LLM Provider (OpenAI-compatible — works with LM Studio, Ollama, llama.cpp, vLLM, OpenRouter, Groq)
    llm_base_url: str = "http://127.0.0.1:1234/v1"
    llm_api_key: str = "lm-studio"
    llm_model: str = "local-model"
    llm_temperature: float = 0.7
    llm_max_tokens: int = 2048
    llm_system_prompt: str = (
        "You are Nexus Code, an expert AI software engineer and multimodal creative director. "
        "Be concise, accurate, and practical."
    )
    use_nexus_memory: bool = True
    # Default engines: nexus-simple drives chat (LocalLLMClient + NexusMemory), nexus-image drives images
    chat_backend: str = "nexus-simple"
    image_backend: str = "nexus-image"
    llm_disable_thinking: bool = True

    # Local vs Cloud execution routing per modality: "local" (default) | "cloud" | "auto"
    execution_modes: Dict[str, str] = field(
        default_factory=lambda: {
            "llm": "local",
            "image": "local",
            "video": "local",
            "tts": "local",
            "stt": "local",
            "depth": "local",
        }
    )
    cloud_base_url: str = "https://openrouter.ai/api/v1"
    cloud_api_key: str = ""
    cloud_llm_model: str = "qwen/qwen-2.5-coder-32b-instruct:free"
    cloud_image_url: str = ""
    cloud_image_model: str = "dall-e-3"
    cloud_audio_url: str = ""
    cloud_tts_model: str = "tts-1"
    cloud_stt_model: str = "whisper-1"

    # Local model management
    model_roots: List[str] = field(default_factory=lambda: ["G:/mdels"])
    models_download_dir: str = ""
    selected_models: Dict[str, str] = field(default_factory=dict)

    # Image Engine (nexus-image v0.3.0 / Z-Image-Turbo)
    image_model_dir: str = ""
    image_spec: str = "nano"
    image_mode: str = "photo"
    quality_tier: str = "standard"  # draft | standard | pro | batch (ADR-04 decoupled from hardware profile)
    max_vram_gb: float | None = None  # None = let active profile use its native VRAM budget
    max_ram_gb: float | None = None   # None = let active profile use its native RAM budget

    # Audio / TTS / Video / 3D optional external OpenAI-compatible endpoints
    audio_api_url: str = ""
    video_api_url: str = ""
    model3d_api_url: str = ""

    # UI preferences
    theme: str = "nexus-dark"
    editor_font_size: int = 14

    @property
    def assets_dir(self) -> Path:
        p = Path(self.data_dir) / "assets"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def chats_dir(self) -> Path:
        p = Path(self.data_dir) / "chats"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def config_path(self) -> Path:
        p = Path(self.data_dir) / "config.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def save(self) -> None:
        self.config_path.write_text(
            json.dumps(asdict(self), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, data_dir: str | None = None, workspace_dir: str | None = None) -> "StudioConfig":
        cfg = cls()
        if data_dir:
            cfg.data_dir = str(Path(data_dir).resolve())
        if cfg.config_path.exists():
            try:
                raw = json.loads(cfg.config_path.read_text(encoding="utf-8"))
                for k, v in raw.items():
                    if hasattr(cfg, k):
                        setattr(cfg, k, v)
            except Exception:
                pass
        if workspace_dir:
            cfg.workspace_dir = str(Path(workspace_dir).resolve())
        # Auto-discover local Z-Image-Turbo if not configured (nexus-image default dir first)
        if not cfg.image_model_dir:
            for cand in (
                Path("G:/mdels/Z-Image-Turbo"),
                Path.home() / "Downloads" / "Z-Image-Turbo",
                Path.home() / "models" / "Z-Image-Turbo",
                Path("C:/models/Z-Image-Turbo"),
            ):
                if cand.is_dir():
                    cfg.image_model_dir = str(cand)
                    break
        return cfg

    def update(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        for k, v in patch.items():
            if hasattr(self, k) and k not in ("data_dir",):
                if k in ("port", "llm_max_tokens", "editor_font_size"):
                    v = int(v)
                elif k in ("llm_temperature",):
                    v = float(v)
                elif k in ("max_vram_gb", "max_ram_gb"):
                    v = None if (v in (None, "", 0, "0", "auto")) else float(v)
                elif k in ("use_nexus_memory", "llm_disable_thinking"):
                    v = bool(v)
                elif k == "model_roots" and isinstance(v, str):
                    v = [s.strip() for s in v.split(";") if s.strip()]
                elif k == "selected_models" and isinstance(v, dict):
                    merged = dict(self.selected_models)
                    merged.update({kk: str(vv) for kk, vv in v.items()})
                    v = merged
                elif k == "execution_modes" and isinstance(v, dict):
                    merged_em = dict(self.execution_modes)
                    for kk, vv in v.items():
                        if str(vv) in ("local", "cloud", "auto"):
                            merged_em[kk] = str(vv)
                    v = merged_em
                setattr(self, k, v)
        self.save()
        return asdict(self)


def get_system_telemetry(cfg: StudioConfig) -> Dict[str, Any]:
    """Return live CPU, RAM, GPU VRAM, SSD disk, and loaded bridge availability."""
    info: Dict[str, Any] = {
        "os": platform.system(),
        "python": platform.python_version(),
        "workspace": cfg.workspace_dir,
        "gpu": None,
        "vram_used_gb": 0.0,
        "vram_total_gb": 0.0,
        "ram_used_gb": 0.0,
        "ram_total_gb": 0.0,
        "ssd_free_gb": 0.0,
        "bridges": {
            "nexus_simple": False,
            "nexus_image": False,
            "torch_cuda": False,
            "ffmpeg": shutil.which("ffmpeg") is not None,
        },
    }

    # Disk space
    try:
        usage = shutil.disk_usage(cfg.data_dir)
        info["ssd_free_gb"] = round(usage.free / (1024 ** 3), 2)
    except Exception:
        pass

    # Process & system RAM on Windows via ctypes (zero deps)
    if os.name == "nt":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            ms = MEMORYSTATUSEX()
            ms.dwLength = ctypes.sizeof(ms)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                info["ram_total_gb"] = round(ms.ullTotalPhys / (1024 ** 3), 2)
                info["ram_used_gb"] = round(
                    (ms.ullTotalPhys - ms.ullAvailPhys) / (1024 ** 3), 2
                )
        except Exception:
            pass

    # Check bridges
    try:
        import nexus_simple  # noqa: F401
        info["bridges"]["nexus_simple"] = True
    except Exception:
        pass
    try:
        import nexus_image  # noqa: F401
        info["bridges"]["nexus_image"] = True
    except Exception:
        pass
    try:
        import torch

        if torch.cuda.is_available():
            info["bridges"]["torch_cuda"] = True
            props = torch.cuda.get_device_properties(0)
            info["gpu"] = props.name
            info["vram_total_gb"] = round(props.total_memory / (1024 ** 3), 2)
            info["vram_used_gb"] = round(
                torch.cuda.memory_allocated(0) / (1024 ** 3), 2
            )
    except Exception:
        pass

    return info


PROVIDER_PRESETS: List[Dict[str, str]] = [
    {"id": "lmstudio", "name": "LM Studio (Local Free)", "base_url": "http://127.0.0.1:1234/v1", "api_key": "lm-studio", "model": "local-model"},
    {"id": "ollama", "name": "Ollama (Local Free)", "base_url": "http://127.0.0.1:11434/v1", "api_key": "ollama", "model": "qwen2.5-coder:7b"},
    {"id": "llama_cpp", "name": "llama.cpp Server (Local Free)", "base_url": "http://127.0.0.1:8080/v1", "api_key": "none", "model": "local"},
    {"id": "vllm", "name": "vLLM (Local Free)", "base_url": "http://127.0.0.1:8000/v1", "api_key": "EMPTY", "model": "Qwen/Qwen2.5-Coder-7B-Instruct"},
    {"id": "openrouter", "name": "OpenRouter (Free Tier / Commercial)", "base_url": "https://openrouter.ai/api/v1", "api_key": "", "model": "qwen/qwen-2.5-coder-32b-instruct:free"},
    {"id": "groq", "name": "Groq (Fast Free Tier)", "base_url": "https://api.groq.com/openai/v1", "api_key": "", "model": "llama-3.3-70b-versatile"},
]
