"""Configurable Vector Memory & Pluggable Embedder Layer for SVYAZ."""
from __future__ import annotations
from array import array
from collections import OrderedDict
from dataclasses import dataclass
import math
import sqlite3
from .._sqlite import close_sqlite_conn, configure_sqlite_conn
from . import _round3_vectors as _r3
from ..contracts import VectorRecord
from .embeddings import (
    BaseEmbedder,
    CallableEmbedder as CallableEmbedder,
    EmbedderConfig,
    HashOfflineEmbedder as HashOfflineEmbedder,
    OpenAIHTTPEmbedder as OpenAIHTTPEmbedder,
    SentenceTransformersEmbedder as SentenceTransformersEmbedder,
    _normalize_vec as _normalize_vec,
    _token_hashes as _token_hashes,
    create_embedder,
)
from .vector_codec import _encode_sqlite_blob, _decode_sqlite_blob

try:
    import numpy as _np
except ImportError:
    _np = None


@dataclass(frozen=True, slots=True)
class VectorHit:
    turn_id: int
    source: str
    text: str
    score: float


@dataclass(frozen=True, slots=True)
class VectorDBConfig:
    backend: str = "sqlite"  # 'sqlite' | 'memory' | 'faiss'
    db_path: str = ":memory:"
    top_k: int = 5
    min_score: float = 0.35
    sqlite_compression: bool = False  # opt-in, lossless versioned BLOBs
    normalize_vectors: bool = False  # opt-in L2 normalization for unnormalized custom embedders
    vector_block_rows: int = 0


def _l2_normalize_np(mat):
    norms = _np.linalg.norm(mat, axis=-1, keepdims=True)
    return mat / _np.where(norms > 1e-12, norms, 1.0)


def _l2_normalize_vec(vec: list[float]) -> list[float]:
    norm = sum(x * x for x in vec) ** 0.5
    if norm <= 1e-12:
        return list(vec)
    inv = 1.0 / norm
    return [x * inv for x in vec]


def _top_indices(scores, k):
    n = len(scores)
    if n >= 1024 and 0 < k <= n // 4 and not _np.isnan(scores).any():
        candidate = _np.argpartition(scores, -k)[-k:]
        vals = scores[candidate]
        # Preserve the original unstable argsort tie ordering, including ties at the cutoff.
        if len(_np.unique(vals)) == k and _np.count_nonzero(scores == vals.min()) == 1:
            return candidate[_np.argsort(vals)[::-1]]
    return _np.argsort(scores)[::-1][:k]


class VectorMemoryIndex:
    """Unified vector index supporting 'sqlite', 'memory', and optional 'faiss' backends."""

    def __init__(
        self,
        db_cfg: VectorDBConfig | None = None,
        embed_cfg: EmbedderConfig | None = None,
        *,
        db_path: str | None = None,
        embed_url: str | None = None,
        embed_model: str | None = None,
        embedder: BaseEmbedder | None = None,
    ):
        self.db_cfg = db_cfg or VectorDBConfig(db_path=db_path or ":memory:")
        if embed_cfg is None:
            embed_cfg = EmbedderConfig(
                model_name=embed_model or "text-embedding-nomic-embed-text-v1.5",
                endpoint_url=embed_url or "http://127.0.0.1:1234/v1/embeddings",
            )
        self.embed_cfg = embed_cfg
        self.embedder = create_embedder(embed_cfg) if embedder is None else embedder
        self._items: list[tuple[int, str, str, list[float] | array]] = []
        self._tombstones: set[int] = set()
        self._tombstone_rows: set[int] = set()
        self._row_by_tid: dict[int, int] = {}
        self._mat_buf = None  # capacity-growing FP32 buffer for amortized O(1) appends
        self._mat_size = 0
        self._qcache: OrderedDict[str, array] = OrderedDict()
        self._qcache_max = 256
        rows = self.db_cfg.vector_block_rows
        if rows < 0 or (rows and (_np is None or self.db_cfg.backend not in ("memory", "sqlite"))):
            raise ValueError("vector_block_rows requires NumPy and memory/sqlite backend")
        self._blocks = _r3.MatrixBlocks(rows) if rows else None
        self.conn = None
        self._faiss_index = None

        if self.db_cfg.backend == "sqlite":
            self.conn = sqlite3.connect(self.db_cfg.db_path, check_same_thread=False)
            try:
                configure_sqlite_conn(self.conn, db_path=self.db_cfg.db_path, synchronous="NORMAL", cache_size=-65536)
                self.conn.execute(
                    "CREATE TABLE IF NOT EXISTS vec_turns ("
                    "turn_id INTEGER PRIMARY KEY, source TEXT NOT NULL, text TEXT NOT NULL, vec BLOB NOT NULL)"
                )
                self._load_sqlite()
            except BaseException:
                # A partially initialized index must not retain an open database.
                self.close()
                raise
        elif self.db_cfg.backend in ("faiss", "faiss_hnsw"):
            import faiss  # noqa: F401
        elif self.db_cfg.backend != "memory":
            raise ValueError(f"Unsupported vector DB backend: {self.db_cfg.backend}")

    @property
    def _mat(self):
        if self._mat_buf is None:
            return None
        return self._mat_buf[: self._mat_size]

    @_mat.setter
    def _mat(self, value) -> None:
        if value is None:
            self._mat_buf = None
            self._mat_size = 0
        else:
            self._mat_buf = value
            self._mat_size = int(value.shape[0])

    def _load_sqlite(self):
        if _np is not None:
            return _r3.load_rows(self, _decode_sqlite_blob)
        rows = self.conn.execute("SELECT turn_id, source, text, vec FROM vec_turns ORDER BY turn_id")
        try:
            for tid, src, txt, blob in rows:
                v = _decode_sqlite_blob(blob)
                self._row_by_tid[tid] = len(self._items)
                self._items.append((tid, src, txt, v))
        finally:
            rows.close()
        self._mat = None

    def _embed_query(self, query: str):
        # Guard against giant queries exceeding embedder token limit
        q_key = query if len(query) <= 1500 else (query[:700] + "\n...\n" + query[-700:])
        if q_key in self._qcache:
            self._qcache.move_to_end(q_key)
            return self._qcache[q_key]
        raw = self.embedder.embed([q_key])[0]
        qv = _l2_normalize_vec(raw) if self.db_cfg.normalize_vectors else raw
        packed_qv = _np.asarray(qv, dtype=_np.float32) if _np is not None else array("d", qv)
        self._qcache[q_key] = packed_qv
        if len(self._qcache) > self._qcache_max:
            self._qcache.popitem(last=False)
        return packed_qv

    def _vector_dim(self) -> int | None:
        if self._blocks is not None:
            return self._blocks.dim
        if self._mat is not None:
            return int(self._mat.shape[1])
        if self._faiss_index is not None:
            return int(self._faiss_index.d)
        for _, _, _, vec in self._items:
            if vec is not None:
                return len(vec)
        return None

    def _prepare_add(self, items: list[tuple[int, str, str]], batch_size: int = 32):
        """Validate every embedding batch and build identical normalized FP32/blob buffers before mutating state."""
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        expected_dim = self._vector_dim()
        prepared_vecs: list[array] = []
        np_rows = []
        use_np = _np is not None
        normalize = self.db_cfg.normalize_vectors
        kind = "f" if use_np else "d"
        for i in range(0, len(items), batch_size):
            chunk = items[i : i + batch_size]
            batch_texts = [t[:2000] for _, _, t in chunk]
            batch = self.embedder.embed(batch_texts)
            if batch is None or len(batch) != len(chunk):
                got = 0 if batch is None else len(batch)
                raise ValueError(f"Embedder batch count mismatch: expected {len(chunk)}, got {got}")
            for raw_vec in batch:
                if use_np:
                    arr64 = _np.asarray(raw_vec, dtype=_np.float64)
                    if arr64.ndim != 1 or arr64.size == 0:
                        raise ValueError("Embedder returned an empty vector")
                    if not bool(_np.isfinite(arr64).all()):
                        raise ValueError("Embedder returned non-finite vector values")
                    dim = int(arr64.size)
                    if expected_dim is None:
                        expected_dim = dim
                    elif dim != expected_dim:
                        raise ValueError(f"Embedding dimension mismatch: expected {expected_dim}, got {dim}")
                    if normalize:
                        norm = float(_np.linalg.norm(arr64))
                        if norm > 1e-12:
                            arr64 = arr64 * (1.0 / norm)
                    arr32 = _np.ascontiguousarray(arr64, dtype=_np.float32)
                    vec_arr = array("f")
                    vec_arr.frombytes(arr32.tobytes())
                    prepared_vecs.append(vec_arr)
                    np_rows.append(arr32)
                else:
                    vals = [float(x) for x in raw_vec]
                    if not vals:
                        raise ValueError("Embedder returned an empty vector")
                    if not all(math.isfinite(x) for x in vals):
                        raise ValueError("Embedder returned non-finite vector values")
                    dim = len(vals)
                    if expected_dim is None:
                        expected_dim = dim
                    elif dim != expected_dim:
                        raise ValueError(f"Embedding dimension mismatch: expected {expected_dim}, got {dim}")
                    if normalize:
                        vals = _l2_normalize_vec(vals)
                    prepared_vecs.append(array(kind, vals))

        sql_rows = []
        new_items: list[tuple[int, str, str, array]] = []
        for (tid, src, txt), vec_arr in zip(items, prepared_vecs):
            new_items.append((tid, src, txt, vec_arr))
            if self.conn is not None:
                blob = vec_arr.tobytes() if vec_arr.typecode == "f" else array("f", vec_arr).tobytes()
                sql_rows.append((tid, src, txt, _encode_sqlite_blob(blob, self.db_cfg.sqlite_compression)))

        mat_chunk = _np.vstack(np_rows) if (use_np and np_rows) else None
        return {"items": new_items, "sql_rows": sql_rows, "mat_chunk": mat_chunk}

    def _commit_prepared(self, prepared) -> None:
        """Persist externally (SQLite/FAISS) first, then publish RAM mutations atomically."""
        new_items = prepared["items"]
        if not new_items:
            return
        sql_rows = prepared["sql_rows"]
        mat_chunk = prepared["mat_chunk"]

        if self.conn is not None:
            try:
                self.conn.executemany("INSERT OR REPLACE INTO vec_turns VALUES (?,?,?,?)", sql_rows)
                self.conn.commit()
            except BaseException:
                try:
                    self.conn.rollback()
                except Exception:
                    pass
                raise
        elif self.db_cfg.backend in ("faiss", "faiss_hnsw"):
            import faiss  # noqa: F401
            if mat_chunk is None:
                raise RuntimeError("NumPy is required for FAISS backend")
            if self._faiss_index is None:
                idx = _r3.faiss_index(self.db_cfg.backend, mat_chunk.shape[1])
                idx.add(mat_chunk)
                self._faiss_index = idx
            else:
                self._faiss_index.add(mat_chunk)

        if _np is not None and self._mat_buf is not None and mat_chunk is not None:
            chunk_rows = int(mat_chunk.shape[0])
            needed = self._mat_size + chunk_rows
            cap = int(self._mat_buf.shape[0])
            if needed > cap:
                new_cap = max(needed, max(16, int(cap * 1.5)))
                new_buf = _np.empty((new_cap, int(mat_chunk.shape[1])), dtype=_np.float32)
                if self._mat_size > 0:
                    new_buf[: self._mat_size] = self._mat_buf[: self._mat_size]
                self._mat_buf = new_buf
            self._mat_buf[self._mat_size : needed] = mat_chunk
            self._mat_size = needed

        if self._blocks is not None:
            self._blocks.append(mat_chunk)
        store_vec = self._blocks is None and (self.db_cfg.backend in ("faiss", "faiss_hnsw") or self._mat_buf is None)
        for tid, src, txt, vec_arr in new_items:
            old_idx = self._row_by_tid.get(tid)
            if old_idx is not None:
                self._tombstone_rows.add(old_idx)
            self._tombstones.discard(tid)
            self._row_by_tid[tid] = len(self._items)
            self._items.append((tid, src, txt, vec_arr if store_vec else None))

    def add_many(self, items: list[tuple[int, str, str]], batch_size: int = 32):
        if not items:
            return
        prepared = self._prepare_add(items, batch_size=batch_size)
        self._commit_prepared(prepared)

    def delete_turns(self, turn_ids) -> int:
        """Delete turns transactionally in SQLite before tombstoning RAM state."""
        to_delete: list[int] = []
        seen_ids: set[int] = set()
        for tid in turn_ids:
            if tid in self._row_by_tid and tid not in self._tombstones and tid not in seen_ids:
                seen_ids.add(tid)
                to_delete.append(tid)
        if not to_delete:
            return 0
        if self.conn is not None:
            try:
                for i in range(0, len(to_delete), 500):
                    chunk = to_delete[i : i + 500]
                    placeholders = ",".join("?" * len(chunk))
                    self.conn.execute(f"DELETE FROM vec_turns WHERE turn_id IN ({placeholders})", chunk)
                self.conn.commit()
            except BaseException:
                try:
                    self.conn.rollback()
                except Exception:
                    pass
                raise
        for tid in to_delete:
            self._tombstones.add(tid)
            self._tombstone_rows.add(self._row_by_tid[tid])
        return len(to_delete)

    def compact(self) -> int:
        """Physically drop tombstoned rows from RAM and compact the cached matrix."""
        if not self._tombstone_rows:
            return 0
        if self._blocks is not None:
            self._blocks.compact(self._tombstone_rows)
        purged = len(self._tombstone_rows)
        kept_indices = [idx for idx in range(len(self._items)) if idx not in self._tombstone_rows]
        self._items = [self._items[idx] for idx in kept_indices]
        self._tombstones.clear()
        self._tombstone_rows.clear()
        self._row_by_tid = {tid: idx for idx, (tid, _, _, _) in enumerate(self._items)}
        if _np is not None and self._mat_buf is not None:
            if kept_indices:
                kept = _np.ascontiguousarray(self._mat_buf[: self._mat_size][kept_indices], dtype=_np.float32)
                self._mat_buf = kept
                self._mat_size = len(kept_indices)
            else:
                self._mat_buf = None
                self._mat_size = 0
        else:
            self._mat = None
        if self.db_cfg.backend in ("faiss", "faiss_hnsw") and self._faiss_index is not None:
            import faiss  # noqa: F401
            self._faiss_index = None
            if self._items:
                mat = _np.asarray([x[3] for x in self._items], dtype="float32")
                self._faiss_index = _r3.faiss_index(self.db_cfg.backend, mat.shape[1])
                self._faiss_index.add(mat)
        return purged

    def search(self, query: str, top_k: int | None = None) -> list[VectorHit]:
        k = top_k or self.db_cfg.top_k
        active = len(self._items) - len(self._tombstone_rows)
        if active <= 0 or k <= 0:
            return []
        qv = self._embed_query(query)
        if self.db_cfg.backend in ("faiss", "faiss_hnsw") and self._faiss_index is not None:
            fetch_k = min(k + len(self._tombstone_rows), len(self._items))
            scores, idxs = self._faiss_index.search(_np.array([qv], dtype="float32"), fetch_k)
            hits = []
            for s, i in zip(scores[0], idxs[0]):
                if i >= 0 and i not in self._tombstone_rows:
                    hits.append(VectorHit(self._items[i][0], self._items[i][1], self._items[i][2], float(s)))
                    if len(hits) >= k:
                        break
            return hits
        if _np is not None:
            if self._blocks is None and self._mat is None:
                self._mat = _np.array([x[3] for x in self._items], dtype=_np.float32)
                # Drop duplicate Python array objects once _mat owns the contiguous buffer.
                self._items = [(tid, src, txt, None) for tid, src, txt, _ in self._items]
            scores = _r3.score_rows(self._mat, self._blocks, qv, self._tombstone_rows)
            top_idx = _top_indices(scores, min(k, active))
            return [
                VectorHit(self._items[i][0], self._items[i][1], self._items[i][2], float(scores[i]))
                for i in top_idx if i not in self._tombstone_rows
            ]
        scored = [
            VectorHit(tid, src, txt, sum(a * b for a, b in zip(qv, v)))
            for idx, (tid, src, txt, v) in enumerate(self._items)
            if idx not in self._tombstone_rows
        ]
        scored.sort(key=lambda h: h.score, reverse=True)
        return scored[:k]

    def records(self):
        """Iterate metadata without exposing or materializing stored vectors."""
        return (
            VectorRecord(tid, src, txt)
            for idx, (tid, src, txt, _) in enumerate(self._items)
            if idx not in self._tombstone_rows
        )

    def record_count(self) -> int:
        return len(self._items) - len(self._tombstone_rows)

    def query_cache_size(self) -> int:
        return len(self._qcache)

    def export_matrix_slab(self, path) -> dict:
        """Persist the dense FP32 matrix into a 4KB-aligned NXSB zero-copy slab."""
        if _np is None:
            raise RuntimeError("NumPy is required for dense matrix slabs")
        from ..runtimes.bus_io import write_aligned_slab

        if self._blocks is not None:
            return write_aligned_slab(path, {"embeddings": self._blocks.dense()})
        if self.db_cfg.backend in ("faiss", "faiss_hnsw") and self._items:
            return write_aligned_slab(path, {"embeddings": _np.array([r[3] for r in self._items], dtype=_np.float32)})
        if self._mat is None:
            if not self._items:
                raise ValueError("vector index is empty")
            self._mat = _np.array([x[3] for x in self._items], dtype=_np.float32)
            self._items = [(tid, src, txt, None) for tid, src, txt, _ in self._items]
        return write_aligned_slab(path, {"embeddings": self._mat})

    def load_matrix_slab(self, path, *, copy: bool = False) -> tuple[int, ...]:
        """Load dense FP32 embeddings from an NXSB zero-copy memory-mapped slab."""
        if _np is None:
            raise RuntimeError("NumPy is required for dense matrix slabs")
        from ..runtimes.bus_io import MappedSlab

        with MappedSlab(path, prefetch=True) as slab:
            arr = slab.view_numpy("embeddings", copy=copy)
            if self._blocks is not None:
                try:
                    if arr.ndim != 2 or arr.shape[0] != len(self._items) or (self._blocks.dim is not None and arr.shape[1] != self._blocks.dim):
                        raise ValueError("slab does not match index")
                    blocks = _r3.MatrixBlocks(self._blocks.rows)
                    blocks.append(arr)
                    self._blocks = blocks
                    return tuple(arr.shape)
                finally:
                    del arr
            self._mat = _np.array(arr, dtype=_np.float32, copy=True)
            del arr
            return tuple(self._mat.shape)

    def close(self):
        if self.conn is not None:
            close_sqlite_conn(self.conn)
            self.conn = None
        if self._blocks is not None:
            self._blocks.clear()
        self._items.clear()
        self._tombstones.clear()
        self._tombstone_rows.clear()
        self._row_by_tid.clear()
        self._qcache.clear()
        self._mat = None
        self._faiss_index = None
