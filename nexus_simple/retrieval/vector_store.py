"""Configurable Vector Memory & Pluggable Embedder Layer for SVYAZ."""
from __future__ import annotations
from array import array
from collections import OrderedDict
import sqlite3
from dataclasses import dataclass
from .._sqlite import close_sqlite_conn, configure_sqlite_conn
from ..contracts import VectorRecord
from .embeddings import (EmbedderConfig, BaseEmbedder, OpenAIHTTPEmbedder,
                         SentenceTransformersEmbedder, HashOfflineEmbedder, CallableEmbedder,
                         create_embedder, _token_hashes, _normalize_vec)
from .vector_codec import _BLOB_MAGIC, _MAX_PACKED_RAW, _encode_sqlite_blob, _decode_sqlite_blob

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
        self._mat = None  # lazy numpy matrix for fast vectorized cosine search
        self._qcache: OrderedDict[str, array] = OrderedDict()
        self._qcache_max = 256
        self.conn = None
        self._faiss_index = None

        if self.db_cfg.backend == "sqlite":
            self.conn = sqlite3.connect(self.db_cfg.db_path)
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
        elif self.db_cfg.backend == "faiss":
            import faiss  # noqa: F401
        elif self.db_cfg.backend != "memory":
            raise ValueError(f"Unsupported vector DB backend: {self.db_cfg.backend}")

    def _load_sqlite(self):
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

    def add_many(self, items: list[tuple[int, str, str]], batch_size: int = 32):
        if not items:
            return
        vecs: list[list[float] | array] = []
        for i in range(0, len(items), batch_size):
            batch_texts = [t[:2000] for _, _, t in items[i : i + batch_size]]
            batch = self.embedder.embed(batch_texts)
            if self.db_cfg.backend == "faiss":
                vecs.extend(batch)
            else:
                # NumPy scores in FP32; the Python fallback uses binary64.
                kind = "f" if _np is not None else "d"
                vecs.extend(array(kind, v) for v in batch)
        rows = []
        new_vecs_for_mat = []
        for (tid, src, txt), v in zip(items, vecs):
            if self.db_cfg.normalize_vectors:
                v_norm = _l2_normalize_vec(list(v))
                v = array("f" if _np is not None else "d", v_norm) if self.db_cfg.backend != "faiss" else v_norm
            old_idx = self._row_by_tid.get(tid)
            if old_idx is not None:
                self._tombstone_rows.add(old_idx)
            self._tombstones.discard(tid)
            self._row_by_tid[tid] = len(self._items)
            self._items.append((tid, src, txt, v))
            new_vecs_for_mat.append(v)
            if self.conn is not None:
                blob = v.tobytes() if isinstance(v, array) and v.typecode == "f" else array("f", v).tobytes()
                rows.append((tid, src, txt, _encode_sqlite_blob(blob, self.db_cfg.sqlite_compression)))
        if _np is not None and self._mat is not None and new_vecs_for_mat:
            chunk = _np.asarray(new_vecs_for_mat, dtype=_np.float32)
            self._mat = _np.vstack((self._mat, chunk))
        if self.conn is not None:
            self.conn.executemany("INSERT OR REPLACE INTO vec_turns VALUES (?,?,?,?)", rows)
            self.conn.commit()
        elif self.db_cfg.backend == "faiss":
            import faiss
            mat = _np.array(vecs, dtype="float32")
            if self._faiss_index is None:
                self._faiss_index = faiss.IndexFlatIP(mat.shape[1])
            self._faiss_index.add(mat)

    def delete_turns(self, turn_ids) -> int:
        """Tombstone turns in memory and delete them from SQLite without rebuilding the index."""
        to_delete = [tid for tid in turn_ids if tid in self._row_by_tid and tid not in self._tombstones]
        if not to_delete:
            return 0
        for tid in to_delete:
            self._tombstones.add(tid)
            self._tombstone_rows.add(self._row_by_tid[tid])
        if self.conn is not None:
            for i in range(0, len(to_delete), 500):
                chunk = to_delete[i : i + 500]
                placeholders = ",".join("?" * len(chunk))
                self.conn.execute(f"DELETE FROM vec_turns WHERE turn_id IN ({placeholders})", chunk)
            self.conn.commit()
        return len(to_delete)

    def compact(self) -> int:
        """Physically drop tombstoned rows from RAM and compact the cached matrix."""
        if not self._tombstone_rows:
            return 0
        purged = len(self._tombstone_rows)
        kept_indices = [idx for idx in range(len(self._items)) if idx not in self._tombstone_rows]
        self._items = [self._items[idx] for idx in kept_indices]
        self._tombstones.clear()
        self._tombstone_rows.clear()
        self._row_by_tid = {tid: idx for idx, (tid, _, _, _) in enumerate(self._items)}
        if _np is not None and self._mat is not None:
            self._mat = self._mat[kept_indices] if kept_indices else None
        else:
            self._mat = None
        if self.db_cfg.backend == "faiss" and self._faiss_index is not None:
            import faiss
            self._faiss_index = None
            if self._items:
                mat = _np.asarray([x[3] for x in self._items], dtype="float32")
                self._faiss_index = faiss.IndexFlatIP(mat.shape[1])
                self._faiss_index.add(mat)
        return purged

    def search(self, query: str, top_k: int | None = None) -> list[VectorHit]:
        k = top_k or self.db_cfg.top_k
        active = len(self._items) - len(self._tombstone_rows)
        if active <= 0 or k <= 0:
            return []
        qv = self._embed_query(query)
        if self.db_cfg.backend == "faiss" and self._faiss_index is not None:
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
            if self._mat is None:
                self._mat = _np.array([x[3] for x in self._items], dtype=_np.float32)
                # Drop duplicate Python array objects once _mat owns the contiguous buffer.
                self._items = [(tid, src, txt, None) for tid, src, txt, _ in self._items]
            scores = self._mat @ qv
            if self._tombstone_rows:
                scores[list(self._tombstone_rows)] = -_np.inf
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
            self._mat = _np.array(arr, dtype=_np.float32, copy=True)
            del arr
            return tuple(self._mat.shape)

    def close(self):
        if self.conn is not None:
            close_sqlite_conn(self.conn)
            self.conn = None
        self._items.clear()
        self._tombstones.clear()
        self._tombstone_rows.clear()
        self._row_by_tid.clear()
        self._qcache.clear()
        self._mat = None
        self._faiss_index = None
