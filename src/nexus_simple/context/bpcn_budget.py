"""Read-only BPCN budget gate. The source of drive values is explicitly supplied."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable


def budget_from_drive(drive_ratio: float) -> dict:
    """Map a measured BPCN drive ratio to the legacy budget policy."""
    if drive_ratio < 1.05:
        mode, top_k, score, scale = "tight", -2, 0.05, 0.65
    elif drive_ratio < 1.35:
        mode, top_k, score, scale = "balanced", -1, 0.02, 0.80
    else:
        mode, top_k, score, scale = "expand", 0, 0.0, 1.0
    return {
        "bpcn_gate": mode,
        "drive_ratio": round(drive_ratio, 4),
        "top_k_delta": top_k,
        "min_score_delta": score,
        "budget_scale": scale,
    }


@dataclass(frozen=True, slots=True)
class BPCNBudgetProvider:
    """Adapt a read-only BPCN runtime probe; does not instantiate the runtime.

    The caller owns the probe and its dependencies. The probe receives only
    the current query, never retrieved documents or permission decisions.
    """

    probe: Callable[[str], float]

    def __post_init__(self) -> None:
        if not callable(self.probe):
            raise TypeError("a callable BPCN drive probe is required")

    def recommend_budget(self, question: str) -> dict:
        raw = self.probe(question)
        if type(raw) not in (int, float):
            raise TypeError("BPCN drive ratio must be a number")
        try:
            drive = float(raw)
        except OverflowError as exc:
            raise ValueError("BPCN drive ratio is not representable") from exc
        if not math.isfinite(drive) or drive < 0:
            raise ValueError("BPCN drive ratio must be finite and non-negative")
        return budget_from_drive(drive)
