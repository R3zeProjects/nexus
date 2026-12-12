#pragma once

#include <cstdint>
#define GGML_NEXUS_TOP1_TAG 0x4e585431
#include <stdexcept>
#if defined(__SSE2__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace nx {
// Use only for raw greedy logits (no probability transform, penalty, grammar
// or backend sampler). No n_vocab array of (id, logit, probability) records.
// Preserve strict > and earliest-index ties, including the first NaN case.
inline int32_t greedy_index(const float * logits, int32_t n) {
    if (!logits || n < 1) throw std::invalid_argument("missing_logits");
    int32_t best = 0, i = 1;
#if defined(__AVX512F__)
    __m512 scores = _mm512_set1_ps(logits[0]);
    __m512i positions = _mm512_setzero_si512();
    __m512i indices = _mm512_setr_epi32(1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16);
    for (; i<=n-16; i+=16) {
        const __m512 v = _mm512_loadu_ps(logits+i);
        const auto beat = _mm512_cmp_ps_mask(v,scores,_CMP_GT_OQ);
        scores = _mm512_mask_mov_ps(scores,beat,v);
        positions = _mm512_mask_mov_epi32(positions,beat,indices);
        indices = _mm512_add_epi32(indices,_mm512_set1_epi32(16));
    }
    alignas(64) int32_t lanes[16];
    _mm512_store_si512(lanes,positions);
    for (auto j : lanes)
        if (logits[j]>logits[best] || (logits[j]==logits[best] && j<best)) best=j;
#elif defined(__AVX2__)
    __m256 scores = _mm256_set1_ps(logits[0]);
    __m256i positions = _mm256_setzero_si256();
    __m256i indices = _mm256_setr_epi32(1,2,3,4,5,6,7,8);
    for (; i<=n-8; i+=8) {
        const __m256 v = _mm256_loadu_ps(logits+i);
        const __m256 beat = _mm256_cmp_ps(v,scores,_CMP_GT_OQ);
        scores = _mm256_blendv_ps(scores,v,beat);
        positions = _mm256_blendv_epi8(positions,indices,_mm256_castps_si256(beat));
        indices = _mm256_add_epi32(indices,_mm256_set1_epi32(8));
    }
    alignas(32) int32_t lanes[8];
    _mm256_store_si256(reinterpret_cast<__m256i *>(lanes),positions);
    for (auto j : lanes)
        if (logits[j]>logits[best] || (logits[j]==logits[best] && j<best)) best=j;
#elif defined(__SSE2__) || defined(_M_X64)
    __m128 scores = _mm_set1_ps(logits[0]);
    __m128i positions = _mm_setzero_si128();
    __m128i indices = _mm_setr_epi32(1,2,3,4);
    for (; i <= n-4; i += 4) {
        const __m128 v = _mm_loadu_ps(logits+i);
        const __m128 beat = _mm_cmpgt_ps(v, scores);
        scores = _mm_or_ps(_mm_and_ps(beat, v), _mm_andnot_ps(beat, scores));
        const __m128i select = _mm_castps_si128(beat);
        positions = _mm_or_si128(_mm_and_si128(select, indices), _mm_andnot_si128(select, positions));
        indices = _mm_add_epi32(indices, _mm_set1_epi32(4));
    }
    alignas(16) int32_t lanes[4];
    _mm_store_si128(reinterpret_cast<__m128i *>(lanes), positions);
    for (auto j : lanes) {
        if (logits[j] > logits[best] || (logits[j] == logits[best] && j < best)) best = j;
    }
#endif
    for (; i < n; ++i) if (logits[i] > logits[best]) best = i;
    return best;
}
} // namespace nx
