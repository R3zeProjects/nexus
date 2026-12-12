// Bit-exact single-row K-dot primitives for a VNNI build. All fp32 scale,
// minimum correction, accumulation and reduction stay in the original loop.
// Each pair is bounded by 2*63*128 < 2^15, so maddubs never saturates.
// Folding the two half-vectors recovers the original eight integer lanes.
#pragma once
// Load the 12 scale bytes and four following bytes from the same K block.
// Callers pass a pointer into the enclosing object, never a 12-byte allocation.
// Unpack eight scales and eight minima in SIMD without 12 mixed-width stores.
#if defined(__AVX2__)
static inline __m256i nx_unpack_k45(const uint8_t * block) {
    const __m128i x = _mm_loadu_si128((const __m128i *)(block+4));
    const __m128i ab = _mm_shuffle_epi32(x,_MM_SHUFFLE(1,1,0,0));
    const __m128i packed = _mm_shuffle_epi32(x,_MM_SHUFFLE(2,2,2,2));
    const __m128i low = _mm_and_si128(ab,_mm_set1_epi8(63));
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(ab,2),_mm_set1_epi8(48));
    const __m128i mid = _mm_blend_epi16(packed,_mm_srli_epi16(packed,4),0xf0);
    const __m128i tail = _mm_or_si128(hi,_mm_and_si128(mid,_mm_set1_epi8(15)));
    return _mm256_cvtepu8_epi16(_mm_blend_epi16(low,tail,0xcc));
}
#endif
#if defined(__clang__)
#define GGML_NX_UNROLL4 _Pragma("clang loop unroll(full)")
#elif defined(__GNUC__) && __GNUC__ >= 8
#define GGML_NX_UNROLL4 _Pragma("GCC unroll 4")
#else
#define GGML_NX_UNROLL4
#endif

#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512DQ__) && defined(__AVX2__) && !defined(GGML_NEXUS_PORTABLE_K)
#define GGML_NEXUS_ZMM_K 1
static inline __m256i nx_fold_k(__m512i acc) {
    return _mm256_add_epi32(_mm512_castsi512_si256(acc), _mm512_extracti64x4_epi64(acc, 1));
}

static inline __m256i nx_dot_k45(const uint8_t * qs, const uint8_t * qh,
                                 const int8_t * q8, __m128i sc) {
    const __m512i scales = _mm512_broadcast_i32x4(sc);
    const __m512i high = qh ? _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)qh)) : _mm512_setzero_si512();
    const __m512i order = _mm512_mask_blend_epi16(0xffff0000u,
                            _mm512_set1_epi16(0x0100), _mm512_set1_epi16(0x0302));
    __m512i a = _mm512_setzero_si512(), b = a;
    GGML_NX_UNROLL4
    for (int j=0; j<4; ++j) {
        const __m512i lo = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)(qs+32*j)));
        const __m512i unpacked = _mm512_mask_srli_epi16(lo, 0xffff0000u, lo, 4);
        __m512i values = _mm512_and_si512(unpacked, _mm512_set1_epi8(15));
        if (qh) {
            const __m512i bit = _mm512_mask_blend_epi16(0xffff0000u,
                _mm512_set1_epi8((char)(1u<<(2*j))), _mm512_set1_epi8((char)(2u<<(2*j))));
            values = _mm512_or_si512(values, _mm512_maskz_set1_epi8(_mm512_test_epi8_mask(high,bit),16));
        }
        const __m512i scale = _mm512_shuffle_epi8(scales, _mm512_add_epi8(order,_mm512_set1_epi8((char)(4*j))));
        const __m512i pairs = _mm512_maddubs_epi16(values, _mm512_loadu_si512((const void *)(q8+64*j)));
        if (j&1) b = _mm512_dpwssd_epi32(b,pairs,scale);
        else     a = _mm512_dpwssd_epi32(a,pairs,scale);
    }
    return nx_fold_k(_mm512_add_epi32(a,b));
}

static inline __m512i nx_k6_scale(__m256i scales, int offset) {
    const __m256i index = _mm256_setr_epi64x(0,0x0101010101010101LL,0x0202020202020202LL,0x0303030303030303LL);
    return _mm512_cvtepi8_epi16(_mm256_shuffle_epi8(scales,
                       _mm256_add_epi8(index,_mm256_set1_epi8((char)offset))));
}
static inline __m256i nx_dot_k6(const uint8_t * ql, const uint8_t * qh, const int8_t * q8, __m128i sc) {
    const __m256i scales = _mm256_broadcastsi128_si256(sc);
    const __m512i left = _mm512_mask_blend_epi16(0xffff0000u,_mm512_set1_epi16(4),_mm512_set1_epi16(2));
    const __m512i right = _mm512_maskz_set1_epi16(0xffff0000u,2);
    const __m512i lo_mask = _mm512_set1_epi8(15), hi_mask = _mm512_set1_epi8(48);
    __m512i a = _mm512_setzero_si512(), b = a;
    for (int j=0; j<2; ++j) {
        const __m512i lo = _mm512_loadu_si512((const void *)(ql+64*j));
        const __m512i hi = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)(qh+32*j)));
        const __m512i v0 = _mm512_or_si512(_mm512_and_si512(lo,lo_mask),
                                            _mm512_and_si512(_mm512_sllv_epi16(hi,left),hi_mask));
        const __m512i v1 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(lo,4),lo_mask),
                                            _mm512_and_si512(_mm512_srlv_epi16(hi,right),hi_mask));
        const __m512i p0 = _mm512_maddubs_epi16(v0, _mm512_loadu_si512((const void *)(q8+128*j)));
        const __m512i p1 = _mm512_maddubs_epi16(v1, _mm512_loadu_si512((const void *)(q8+128*j+64)));
        a = _mm512_dpwssd_epi32(a,p0,nx_k6_scale(scales,8*j));
        b = _mm512_dpwssd_epi32(b,p1,nx_k6_scale(scales,8*j+4));
    }
    return nx_fold_k(_mm512_add_epi32(a,b));
}
#endif
