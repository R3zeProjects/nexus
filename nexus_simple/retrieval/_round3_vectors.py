"""Numerical helpers for the optional NumPy path. No eager NumPy import."""

class MatrixBlocks:
    def __init__(self, rows):
        if rows < 1:
            raise ValueError('block_rows must be positive')
        self.rows = rows
        self.parts = []
        self.size = 0
        self.dim = None

    def clear(self):
        self.parts.clear()
        self.size = 0
        self.dim = None

    def append(self, mat):
        import numpy as np
        n, d = mat.shape
        if self.dim is not None and self.dim != d:
            raise ValueError('block dimension mismatch')
        self.dim = d
        done = 0
        while done < n:
            block, pos = divmod(self.size, self.rows)
            if block == len(self.parts):
                self.parts.append(np.empty((self.rows, d), np.float32))
            take = min(self.rows - pos, n - done)
            self.parts[block][pos:pos + take] = mat[done:done + take]
            self.size += take
            done += take

    def views(self):
        for i, block in enumerate(self.parts):
            yield i * self.rows, block[:min(self.rows, self.size - i*self.rows)]

    def dense(self):
        import numpy as np
        if not self.size:
            raise ValueError('empty matrix')
        return np.concatenate([b for _, b in self.views()])

    def compact(self, dead):
        # Forward stable compaction; at most one block worth of embeddings copied at once.
        import numpy as np
        write = 0
        for start, view in self.views():
            ids = np.fromiter((j for j in range(len(view)) if start+j not in dead), dtype=np.intp)
            if not len(ids):
                continue
            tmp = view[ids]
            off = 0
            while off < len(tmp):
                i, p = divmod(write, self.rows)
                take = min(self.rows-p, len(tmp)-off)
                self.parts[i][p:p+take] = tmp[off:off+take]
                write += take
                off += take
        self.size = write
        del self.parts[(write+self.rows-1)//self.rows:]
        if not write:
            self.dim = None


def score_rows(matrix, blocks, query, dead):
    import numpy as np
    if blocks is None and (not dead or len(dead)*4 < len(matrix)):
        scores = matrix @ query
        if dead:
            scores[list(dead)] = -np.inf
        return scores
    n = blocks.size if blocks is not None else len(matrix)
    scores = np.full(n, -np.inf, dtype=np.float32)
    mask = None
    if dead:
        mask = np.ones(n, dtype=bool)
        mask[np.fromiter(dead, dtype=np.intp, count=len(dead))] = False
    views = blocks.views() if blocks is not None else ((i, matrix[i:i+1024]) for i in range(0,n,1024))
    for start, mat in views:
        dst = scores[start:start+len(mat)]
        live = None if mask is None else mask[start:start+len(mat)]
        if live is None or live.all():
            dst[:] = mat @ query
        elif live.any():
            dst[live] = mat[live] @ query
    return scores


def load_rows(index, decode):
    """Count and cursor use one SQLite snapshot; no second full-size embedding copy."""
    import numpy as np
    db = index.conn
    db.execute('SAVEPOINT nx_load_vectors')
    try:
        count = db.execute('SELECT COUNT(*) FROM vec_turns').fetchone()[0]
        mat = None
        dim = None
        for i,(tid,src,txt,blob) in enumerate(db.execute('SELECT turn_id,source,text,vec FROM vec_turns ORDER BY turn_id')):
            v = np.asarray(decode(blob), dtype=np.float32)
            if v.ndim != 1 or not len(v) or (dim is not None and len(v) != dim):
                raise ValueError('inconsistent stored vector dimension')
            if dim is None:
                dim = len(v)
                if index._blocks is None:
                    mat = np.empty((count, dim), dtype=np.float32)
            if index._blocks is None:
                mat[i] = v
            else:
                index._blocks.append(v[None,:])
            index._row_by_tid[tid] = i
            index._items.append((tid, src, txt, None))
        index._mat = mat
    except BaseException:
        db.execute('ROLLBACK TO nx_load_vectors')
        raise
    finally:
        db.execute('RELEASE nx_load_vectors')


def faiss_index(backend, dim):
    import faiss
    if backend == 'faiss_hnsw':
        idx = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
        idx.hnsw.efConstruction = 100
        idx.hnsw.efSearch = 64
        return idx
    return faiss.IndexFlatIP(dim)
