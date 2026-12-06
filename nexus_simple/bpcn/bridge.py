"""BPCN 512-neuron / 10-bank streaming memory engine bridge for nexus_simple."""
from __future__ import annotations
from collections import OrderedDict
from functools import lru_cache
import hashlib
import re
from typing import Any, Sequence

from .legacy import load_continuous
from .svyaz import BANKS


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
        # Compute exact neuron slice ranges for each of the 10 BPCN banks
        self._bank_slices: list[tuple[str, int, int, str]] = []
        pos = 0
        for name, width, role in BANKS:
            self._bank_slices.append((name, pos, pos + width, role))
            pos += width

    def _encode_vec(self, text: str, *, write: bool) -> list[float]:
        """Deterministic 24-dim continuous feature encoding + explicit channel-8 write gate."""
        vec = [0.0] * 24
        tokens = re.findall(r"[^\W_]+", text.casefold(), re.UNICODE)
        for tok in tokens[:64]:
            idx, sign = _token_bucket(tok)
            vec[idx] += sign * 0.25
        # Normalize semantic channels [0..7] into tanh-friendly range
        norm = sum(v * v for v in vec[:8]) ** 0.5 or 1.0
        for i in range(8):
            vec[i] = max(-1.0, min(1.0, vec[i] / norm))
        # Channel 8 is the explicit authorized write gate; FPN event channels stay 0.
        vec[8] = 1.0 if write else 0.0
        return vec

    def _encode_text(self, text: str, *, write: bool) -> Any:
        vec = self._encode_vec(text, write=write)
        return self._torch.tensor(vec, dtype=self._torch.float32).view(1, 1, 24)

    def step(self, text: str, *, write: bool = False) -> dict[str, Any]:
        """Advance BPCN MergeCore by one turn/query tick."""
        x = self._encode_text(text, write=write)
        with self._torch.no_grad():
            hs, _, new_state, _ = self.core(x, self.state)
        self.state = new_state.detach()
        self.steps += 1
        if write:
            self.writes += 1
        else:
            self.reads += 1
        return self.telemetry(hs[0, -1])

    def step_many(self, items: Sequence[tuple[str, bool]]) -> dict[str, Any]:
        """Advance BPCN MergeCore across a sequence in one fused PyTorch forward pass."""
        if not items:
            return self.telemetry()
        if len(items) == 1:
            txt, wr = items[0]
            return self.step(txt, write=wr)
        rows = [self._encode_vec(txt, write=wr) for txt, wr in items]
        x = self._torch.tensor(rows, dtype=self._torch.float32).unsqueeze(0)  # [1, T, 24]
        with self._torch.no_grad():
            hs, _, new_state, _ = self.core(x, self.state)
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
            hs, _, probe_state, _ = self.core(x, self.state)
        h = hs[0, -1]
        bank_norms = {
            name: float(h[s:e].norm().item())
            for name, s, e, _ in self._bank_slices
        }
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
                "weight_bytes": self.weight_bytes(),
                "steps": 0,
                "writes": 0,
                "reads": 0,
                "fast_norm": 0.0,
                "long_norm": 0.0,
            }
        h = h_vec if h_vec is not None else self.state.h[0]
        bank_norms = {
            name: round(float(h[s:e].norm().item()), 4)
            for name, s, e, _ in self._bank_slices
        }
        return {
            "enabled": True,
            "seed": self.seed,
            "neurons": 512,
            "banks": len(BANKS),
            "weight_bytes": self.weight_bytes(),
            "steps": self.steps,
            "writes": self.writes,
            "reads": self.reads,
            "fast_norm": round(float(self.state.fast.norm().item()), 4),
            "long_norm": round(float(self.state.long.norm().item()), 4),
            "bank_norms": bank_norms,
        }

    def reset(self):
        self.state = None
        self.steps = 0
        self.writes = 0
        self.reads = 0
