"""Query budget policy, replaceable independently of memory and generation."""
from __future__ import annotations
from ..contracts import RetrievalBudget
from ..lexical_data import LEXICAL_RULES


def adaptive_budget(question, count, bpcn, *, model_ctx_tokens, reserve_reply_tokens,
                    min_mem_tokens, max_mem_tokens):
    est_q_tokens = max(16, int(len(question) / 3.5))
    free_tokens = max(min_mem_tokens, model_ctx_tokens - reserve_reply_tokens - est_q_tokens)
    budget = min(max_mem_tokens, free_tokens)
    lowered = question.lower()
    complex_query = len(question) > 120 or any(m in lowered for m in LEXICAL_RULES['retrieval']['complexity_markers'])
    multi_clause = complex_query and (
        len(question) > 220 or (question.count(',') + question.count(';') + question.count('\n')) >= 2
    )
    if not complex_query and count < 30:
        top_k = 2
    elif multi_clause:
        top_k = 10 if count > 150 else 8
    elif complex_query or count > 150:
        top_k = 6
    else:
        top_k = 4

    min_score = 0.18 if multi_clause else (0.25 if complex_query else 0.35)
    gate = None
    if bpcn is not None and not complex_query:
        gate = bpcn.recommend_budget(question)
        top_k = max(2, top_k + gate['top_k_delta'])
        min_score = round(min(0.55, min_score + gate['min_score_delta']), 3)
        budget = max(min_mem_tokens, int(budget * gate['budget_scale']))
    return RetrievalBudget(top_k, min_score, budget, gate)
