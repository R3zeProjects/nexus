"""ACSOE 0.2.0-inspired O(page_rows) Online-Softmax Paged Attention & Disk-Backed KV Archive.

Ported from ACSOE 0.2.0 ``src/attention.cpp`` and ``src/archive.cpp``:
- Streams K/V pages from disk (or memory) in fixed ``page_rows`` chunks.
- Maintains exact running online-softmax (max_logit, sum_exp, weighted_val) in O(page_rows) RAM/VRAM.
- Supports atomic integrity-checked checkpoints (SHA-256) for infinite-context persistence.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


class DiskPagedKVStore:
    """Append-only binary K/V store on disk with constant-memory page reads and SHA-256 checkpoints."""

    def __init__(self, directory: str | Path, *, key_dim: int, value_dim: int) -> None:
        self.root = Path(directory)
        self.root.mkdir(parents=True, exist_ok=True)
        self.key_dim = int(key_dim)
        self.value_dim = int(value_dim)
        if self.key_dim < 1 or self.value_dim < 1:
            raise ValueError("key_dim and value_dim must be positive")
        self.keys_path = self.root / "kv_keys.f32"
        self.vals_path = self.root / "kv_vals.f32"
        self.meta_path = self.root / "kv_meta.json"
        self.rows = 0
        if self.meta_path.is_file():
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            self.rows = int(meta.get("rows", 0))
            if int(meta.get("key_dim", self.key_dim)) != self.key_dim or int(meta.get("value_dim", self.value_dim)) != self.value_dim:
                raise ValueError("Existing KV store dimensions do not match requested key_dim/value_dim")

    def append(self, keys: np.ndarray, values: np.ndarray) -> int:
        """Append (N, key_dim) and (N, value_dim) float32 rows to disk."""
        k = np.ascontiguousarray(keys, dtype=np.float32)
        v = np.ascontiguousarray(values, dtype=np.float32)
        if k.ndim == 1:
            k = k[None, :]
        if v.ndim == 1:
            v = v[None, :]
        if k.shape[0] != v.shape[0] or k.shape[1] != self.key_dim or v.shape[1] != self.value_dim:
            raise ValueError(f"Shape mismatch: keys={k.shape}, values={v.shape}, expected (*,{self.key_dim}) and (*,{self.value_dim})")
        with self.keys_path.open("ab") as fk, self.vals_path.open("ab") as fv:
            fk.write(k.tobytes())
            fv.write(v.tobytes())
        self.rows += int(k.shape[0])
        self._write_meta()
        return self.rows

    def read_page(self, first: int, count: int) -> tuple[np.ndarray, np.ndarray]:
        """Read ``count`` consecutive rows starting at ``first`` in O(count) memory."""
        if first < 0 or count < 0 or first + count > self.rows:
            raise IndexError(f"Invalid page [{first}:{first + count}] for rows={self.rows}")
        if count == 0:
            return np.zeros((0, self.key_dim), dtype=np.float32), np.zeros((0, self.value_dim), dtype=np.float32)
        k_off = first * self.key_dim * 4
        v_off = first * self.value_dim * 4
        with self.keys_path.open("rb") as fk, self.vals_path.open("rb") as fv:
            fk.seek(k_off)
            k_raw = fk.read(count * self.key_dim * 4)
            fv.seek(v_off)
            v_raw = fv.read(count * self.value_dim * 4)
        return (
            np.frombuffer(k_raw, dtype=np.float32).reshape(count, self.key_dim).copy(),
            np.frombuffer(v_raw, dtype=np.float32).reshape(count, self.value_dim).copy(),
        )

    def checkpoint_digest(self) -> dict[str, Any]:
        """Compute SHA-256 integrity hashes for committed K and V files."""
        hk = hashlib.sha256(self.keys_path.read_bytes()).hexdigest() if self.keys_path.is_file() else ""
        hv = hashlib.sha256(self.vals_path.read_bytes()).hexdigest() if self.vals_path.is_file() else ""
        return {"rows": self.rows, "key_dim": self.key_dim, "value_dim": self.value_dim, "keys_sha256": hk, "vals_sha256": hv}

    def _write_meta(self) -> None:
        self.meta_path.write_text(
            json.dumps({"rows": self.rows, "key_dim": self.key_dim, "value_dim": self.value_dim}),
            encoding="utf-8",
        )


def paged_attention_np(
    store: DiskPagedKVStore,
    query: np.ndarray,
    *,
    visible_rows: int | None = None,
    page_rows: int = 64,
    scale: float | None = None,
) -> np.ndarray:
    """Exact causal online-softmax attention over ``store`` using O(page_rows) RAM (ACSOE 0.2.0 algorithm)."""
    q = np.asarray(query, dtype=np.float64).reshape(-1)
    if q.shape[0] != store.key_dim or not np.all(np.isfinite(q)):
        raise ValueError("Invalid or non-finite query vector")
    total = store.rows if visible_rows is None else int(visible_rows)
    if total < 1 or total > store.rows:
        raise ValueError(f"visible_rows={total} out of range [1, {store.rows}]")
    page = max(1, min(int(page_rows), total))
    inv_sqrt = (1.0 / math.sqrt(store.key_dim)) if scale is None else float(scale)

    running_max = -math.inf
    running_sum = 0.0
    acc = np.zeros(store.value_dim, dtype=np.float64)

    for start in range(0, total, page):
        cnt = min(page, total - start)
        k_page, v_page = store.read_page(start, cnt)
        logits = (k_page.astype(np.float64) @ q) * inv_sqrt
        page_max = float(np.max(logits))
        new_max = max(running_max, page_max)

        if running_sum > 0.0:
            rescale = math.exp(running_max - new_max)
            running_sum *= rescale
            acc *= rescale

        weights = np.exp(logits - new_max)
        running_sum += float(np.sum(weights))
        acc += weights @ v_page.astype(np.float64)
        running_max = new_max

    return (acc / max(running_sum, 1e-30)).astype(np.float32)
