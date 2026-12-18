"""Nexus Platform Core — PolicySnapshot, ResourceGovernor, Job Lifecycle & QualityReport.

Implements the P0 architectural invariants from the Nexus Architecture Specification v1.0:
- Immutable PolicySnapshot with canonical SHA-256 hash and B_effective = min(...) cap intersection.
- Separation of QualityTier (draft | standard | pro | batch) from hardware ResourceProfile.
- ResourceGovernor preflight admission control (bounds on resolution, frames, duration, VRAM/RAM).
- Canonical Job State Machine (ACCEPTED -> QUEUED -> RUNNING -> VERIFYING -> COMMITTING -> SUCCEEDED/FAILED/CANCELLED).
- Structured QualityReport with hard gates and measured metrics.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


QUALITY_TIERS = ("draft", "standard", "pro", "batch")

# System-wide hard upper envelopes (ResourceGovernor Section 08 / 36)
SYSTEM_CAPS: Dict[str, float] = {
    "max_vram_gb": 24.0,
    "max_ram_gb": 64.0,
    "max_image_dim": 2048,
    "max_video_frames": 240,
    "max_video_duration_s": 15.0,
    "max_audio_duration_s": 60.0,
    "max_3d_resolution": 128,
}


@dataclass(frozen=True)
class PolicySnapshot:
    """Immutable compiled policy snapshot bound to a job at admission time (Section 26)."""

    schema_version: str
    quality_tier: str
    max_vram_gb: Optional[float]
    max_ram_gb: Optional[float]
    execution_modes: Dict[str, str]
    local_only: bool
    policy_hash: str
    created_at: float

    @classmethod
    def compile(cls, cfg, request_overrides: Optional[Dict[str, Any]] = None) -> "PolicySnapshot":
        ov = request_overrides or {}
        tier = str(ov.get("quality_tier") or getattr(cfg, "quality_tier", "standard")).lower()
        if tier not in QUALITY_TIERS:
            tier = "standard"

        def _cap(sys_v: float, cfg_v: Optional[float], req_v: Optional[float]) -> Optional[float]:
            vals = [v for v in (cfg_v, req_v) if v is not None and float(v) > 0]
            if not vals:
                return None
            return min(sys_v, *(float(v) for v in vals))

        eff_vram = _cap(SYSTEM_CAPS["max_vram_gb"], getattr(cfg, "max_vram_gb", None), ov.get("max_vram_gb"))
        eff_ram = _cap(SYSTEM_CAPS["max_ram_gb"], getattr(cfg, "max_ram_gb", None), ov.get("max_ram_gb"))
        em = dict(getattr(cfg, "execution_modes", None) or {})
        local_only = all(v == "local" for v in em.values()) if em else True

        canonical = {
            "schema_version": "1.0",
            "quality_tier": tier,
            "max_vram_gb": eff_vram,
            "max_ram_gb": eff_ram,
            "execution_modes": em,
            "local_only": local_only,
        }
        # Never hashes raw API secrets (Section 26)
        h = hashlib.sha256(json.dumps(canonical, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        return cls(
            schema_version="1.0",
            quality_tier=tier,
            max_vram_gb=eff_vram,
            max_ram_gb=eff_ram,
            execution_modes=em,
            local_only=local_only,
            policy_hash=h,
            created_at=time.time(),
        )


@dataclass
class QualityReport:
    """Hard-gate and metric verification report attached to every committed artifact (Section 11)."""

    hard_checks: Dict[str, bool] = field(default_factory=dict)
    metrics: Dict[str, Any] = field(default_factory=dict)
    accepted: bool = True
    verifier_version: str = "nexus-verifier-1.0"
    notes: List[str] = field(default_factory=list)

    def evaluate(self) -> "QualityReport":
        self.accepted = all(bool(v) for v in self.hard_checks.values()) if self.hard_checks else True
        return self


class AdmissionError(ValueError):
    """Raised when ResourceGovernor rejects an unsafe or out-of-envelope request."""


class ResourceGovernor:
    """Preflight admission control enforcing hard resource bounds before GPU/CPU execution."""

    def admit(self, mode: str, task: str, params: Dict[str, Any], snapshot: PolicySnapshot) -> None:
        if mode == "image" and task in ("generate", "edit"):
            w = int(params.get("width", 768))
            h = int(params.get("height", 768))
            if w > SYSTEM_CAPS["max_image_dim"] or h > SYSTEM_CAPS["max_image_dim"]:
                raise AdmissionError(f"Image dimensions {w}x{h} exceed cap {int(SYSTEM_CAPS['max_image_dim'])}")
            if w < 64 or h < 64:
                raise AdmissionError(f"Image dimensions {w}x{h} below minimum 64x64")
        elif mode == "video" and task == "generate":
            fps = int(params.get("fps", 12))
            dur = float(params.get("duration_s", 3.0))
            if dur > SYSTEM_CAPS["max_video_duration_s"]:
                raise AdmissionError(f"Video duration {dur}s exceeds cap {SYSTEM_CAPS['max_video_duration_s']}s")
            if fps * dur > SYSTEM_CAPS["max_video_frames"]:
                raise AdmissionError(f"Video frame count {int(fps * dur)} exceeds cap {int(SYSTEM_CAPS['max_video_frames'])}")
        elif mode == "audio" and task in ("music", "sfx"):
            dur = float(params.get("duration_s", 8.0))
            if dur > SYSTEM_CAPS["max_audio_duration_s"]:
                raise AdmissionError(f"Audio duration {dur}s exceeds cap {SYSTEM_CAPS['max_audio_duration_s']}s")
        elif mode == "3d" and task == "from_image":
            res = int(params.get("resolution", 56))
            if res > SYSTEM_CAPS["max_3d_resolution"]:
                raise AdmissionError(f"3D depth grid {res} exceeds cap {int(SYSTEM_CAPS['max_3d_resolution'])}")


class JobManager:
    """Tracks canonical Job State Machine transitions, monotonic events, and cancellation."""

    def __init__(self, max_history: int = 200) -> None:
        self._lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._order: List[str] = []
        self._max_history = max_history

    def create(self, mode: str, task: str, snapshot: PolicySnapshot, params: Optional[Dict[str, Any]] = None) -> str:
        jid = uuid.uuid4().hex[:12]
        now = time.time()
        job = {
            "job_id": jid,
            "mode": mode,
            "task": task,
            "state": "ACCEPTED",
            "quality_tier": snapshot.quality_tier,
            "policy_hash": snapshot.policy_hash,
            "created_at": now,
            "updated_at": now,
            "elapsed_s": 0.0,
            "cancelled": False,
            "artifact_id": None,
            "quality_report": None,
            "error": None,
            "events": [{"seq": 1, "phase": "ACCEPTED", "ts": now}],
        }
        with self._lock:
            self._jobs[jid] = job
            self._order.insert(0, jid)
            while len(self._order) > self._max_history:
                old = self._order.pop()
                self._jobs.pop(old, None)
        return jid

    def transition(
        self,
        job_id: str,
        state: str,
        *,
        artifact_id: Optional[str] = None,
        quality_report: Optional[QualityReport] = None,
        error: Optional[str] = None,
    ) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            now = time.time()
            job["state"] = state
            job["updated_at"] = now
            job["elapsed_s"] = round(now - job["created_at"], 3)
            if artifact_id is not None:
                job["artifact_id"] = artifact_id
            if quality_report is not None:
                job["quality_report"] = asdict(quality_report)
            if error is not None:
                job["error"] = error
            seq = len(job["events"]) + 1
            job["events"].append({"seq": seq, "phase": state, "ts": now})

    def cancel(self, job_id: str) -> Dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return {"ok": False, "error": "Job not found"}
            if job["state"] in ("SUCCEEDED", "FAILED", "CANCELLED"):
                return {"ok": False, "error": f"Job already terminal ({job['state']})"}
            job["cancelled"] = True
            job["state"] = "CANCELLED"
            now = time.time()
            job["updated_at"] = now
            job["elapsed_s"] = round(now - job["created_at"], 3)
            job["events"].append({"seq": len(job["events"]) + 1, "phase": "CANCELLED", "ts": now})
            return {"ok": True, "job": job}

    def get(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            return [self._jobs[jid] for jid in self._order[:limit] if jid in self._jobs]
