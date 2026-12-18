"""BPCN 512-neuron / 10-bank streaming memory engine bridge for nexus_simple."""
from __future__ import annotations
from functools import lru_cache
import hashlib
import math
import re
from typing import Any, Sequence

from .legacy import load_continuous
from .svyaz import BANKS

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


@lru_cache(maxsize=16384)
def _token_bucket(tok: str) -> tuple[int, float]:
    h = hashlib.blake2s(tok.encode("utf-8"), digest_size=4).digest()
    idx = int.from_bytes(h[:2], "little") % 8
    sign = 1.0 if (h[2] & 1) else -1.0
    return idx, sign


class BPCNEngine:
    """Streams turns and queries through the 512-neuron, 10-bank BPCN MergeCore.

    Maintains persistent MergeState (h, m, fast 16x32, long 16x32) with an explicit
    write gate (channel 8) so read-only queries never corrupt long-term associative state.
    """

    def __init__(self, seed: int = 11, *, compressed_path=None, compact_recurrence: bool = False,
                 packed_bits: int | None = None):
        import torch

        self._torch = torch
        self.seed = seed
        self.packed_bits = packed_bits
        self.core = load_continuous(seed=seed, native=False, compressed_path=compressed_path)
        if compact_recurrence:
            self.core.enable_compact_inference()
        if packed_bits is not None:
            from ..runtimes.packed_layers import pack_module
            pack_module(self.core, bits=packed_bits)
        self.state = None
        self.steps = 0
        self.writes = 0
        self.reads = 0
        self._last_probe: tuple[str, int, int, Any, Any] | None = None
        # Compute exact neuron slice ranges for each of the 10 BPCN banks
        self._bank_slices: list[tuple[str, int, int, str]] = []
        pos = 0
        for name, width, role in BANKS:
            self._bank_slices.append((name, pos, pos + width, role))
            pos += width
        self._cached_weight_bytes = self.weight_bytes()

    def _encode_vec(self, text: str, *, write: bool) -> list[float]:
        """Deterministic 24-dim continuous feature encoding + explicit channel-8 write gate."""
        vec = [0.0] * 24
        tokens = _TOKEN_RE.findall(text.casefold())
        for tok in tokens[:64]:
            idx, sign = _token_bucket(tok)
            vec[idx] += sign * 0.25
        # Normalize semantic channels [0..7] into tanh-friendly range
        norm = math.hypot(*vec[:8]) or 1.0
        inv_norm = 1.0 / norm
        for i in range(8):
            v = vec[i] * inv_norm
            vec[i] = -1.0 if v < -1.0 else (1.0 if v > 1.0 else v)
        # Channel 8 is the explicit authorized write gate; FPN event channels stay 0.
        vec[8] = 1.0 if write else 0.0
        return vec

    def _encode_text(self, text: str, *, write: bool) -> Any:
        vec = self._encode_vec(text, write=write)
        return self._torch.tensor(vec, dtype=self._torch.float32).view(1, 1, 24)

    def _bank_norms(self, h: Any, *, digits: int | None = None) -> dict[str, float]:
        h_sq = (h * h).tolist()
        if digits is None:
            return {name: math.sqrt(sum(h_sq[s:e])) for name, s, e, _ in self._bank_slices}
        return {name: round(math.sqrt(sum(h_sq[s:e])), digits) for name, s, e, _ in self._bank_slices}

    def step(self, text: str, *, write: bool = False) -> dict[str, Any]:
        """Advance BPCN MergeCore by one turn/query tick."""
        probe = self._last_probe
        self._last_probe = None
        if not write and probe is not None and probe[0] == text and probe[1] == id(self.state) and probe[2] == self.steps:
            h_last, new_state = probe[3], probe[4]
        else:
            x = self._encode_text(text, write=write)
            with self._torch.no_grad():
                hs, _, new_state, _ = self.core.execute(x, self.state)
            h_last = hs[0, -1]
            new_state = new_state.detach()
        self.state = new_state
        self.steps += 1
        if write:
            self.writes += 1
        else:
            self.reads += 1
        return self.telemetry(h_last)

    def step_many(self, items: Sequence[tuple[str, bool]]) -> dict[str, Any]:
        """Advance BPCN MergeCore across a sequence in one fused PyTorch forward pass."""
        if not items:
            return self.telemetry()
        if len(items) == 1:
            txt, wr = items[0]
            return self.step(txt, write=wr)
        self._last_probe = None
        rows = [self._encode_vec(txt, write=wr) for txt, wr in items]
        x = self._torch.tensor(rows, dtype=self._torch.float32).unsqueeze(0)  # [1, T, 24]
        with self._torch.no_grad():
            hs, _, new_state, _ = self.core.execute(x, self.state)
        self.state = new_state.detach()
        self.steps += len(items)
        writes_count = sum(1 for _, wr in items if wr)
        self.writes += writes_count
        self.reads += len(items) - writes_count
        return self.telemetry(hs[0, -1])

    def recommend_budget(self, question: str) -> dict[str, Any]:
        """Read-only BPCN probe to guide context compression (top_k, min_score, budget_scale)."""
        x = self._encode_text(question, write=False)
        with self._torch.no_grad():
            hs, _, probe_state, _ = self.core.execute(x, self.state)
        h_last = hs[0, -1]
        self._last_probe = (question, id(self.state), self.steps, h_last, probe_state.detach())
        bank_norms = self._bank_norms(h_last)
        salience = bank_norms.get("salience", 0.0)
        attention = bank_norms.get("attention", 0.0)
        hippo = bank_norms.get("hippocampus", 0.0)
        long_n = float(probe_state.long.norm().item()) if probe_state is not None else 0.0
        # Normalized load: how strongly BPCN reacts relative to stored long-term state
        drive_ratio = (salience + attention) / max(1.0, hippo + long_n)
        if drive_ratio < 1.05:
            # Focused/low-novelty query: aggressively compress context
            mode = "tight"
            top_k_delta = -2
            min_score_delta = 0.05
            budget_scale = 0.65
        elif drive_ratio < 1.35:
            mode = "balanced"
            top_k_delta = -1
            min_score_delta = 0.02
            budget_scale = 0.80
        else:
            mode = "expand"
            top_k_delta = 0
            min_score_delta = 0.0
            budget_scale = 1.0
        return {
            "bpcn_gate": mode,
            "drive_ratio": round(drive_ratio, 4),
            "top_k_delta": top_k_delta,
            "min_score_delta": min_score_delta,
            "budget_scale": budget_scale,
        }

    def weight_bytes(self) -> int:
        from ..runtimes.packed_layers import module_tensor_bytes
        return module_tensor_bytes(self.core)

    def telemetry(self, h_vec: Any | None = None) -> dict[str, Any]:
        """Return compact BPCN bank norms and fast/long associative store norms."""
        if self.state is None:
            return {
                "enabled": True,
                "seed": self.seed,
                "neurons": 512,
                "banks": len(BANKS),
                "weight_bytes": self._cached_weight_bytes,
                "steps": 0,
                "writes": 0,
                "reads": 0,
                "fast_norm": 0.0,
                "long_norm": 0.0,
            }
        h = h_vec if h_vec is not None else self.state.h[0]
        return {
            "enabled": True,
            "seed": self.seed,
            "neurons": 512,
            "banks": len(BANKS),
            "weight_bytes": self._cached_weight_bytes,
            "steps": self.steps,
            "writes": self.writes,
            "reads": self.reads,
            "fast_norm": round(float(self.state.fast.norm().item()), 4),
            "long_norm": round(float(self.state.long.norm().item()), 4),
            "bank_norms": self._bank_norms(h, digits=4),
        }

    def reset(self):
        self.state = None
        self.steps = 0
        self.writes = 0
        self.reads = 0
        self._last_probe = None
