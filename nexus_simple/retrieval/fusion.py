"""Rank fusion independent of index/storage implementations."""
from __future__ import annotations


def reciprocal_rank_fusion(vector_hits, evidence_hits):
    """Preserve the existing RRF tie order and dynamically scale capacity with vector_hits."""
    rrf_scores: dict[int, float] = {}
    payload: dict[int, tuple[str, str]] = {}
    for rank, hit in enumerate(vector_hits):
        rrf_scores[hit.turn_id] = rrf_scores.get(hit.turn_id, 0.0) + 1.0 / (60.0 + rank)
        payload[hit.turn_id] = (hit.source, hit.text)
    for rank, item in enumerate(evidence_hits):
        suffix = item.source.split('_')[-1]
        tid = int(suffix) if '_' in item.source and suffix.isdigit() else 0
        if tid:
            rrf_scores[tid] = rrf_scores.get(tid, 0.0) + 1.0 / (60.0 + rank)
            if tid not in payload:
                payload[tid] = (item.source, item.text)
    limit = max(4, len(vector_hits))
    top = sorted(rrf_scores, key=lambda tid: rrf_scores[tid], reverse=True)[:limit]
    return [(tid, payload[tid]) for tid in sorted(top)]
