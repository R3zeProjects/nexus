// Share each live F32 activation vector between adjacent dense rows.
// The four accumulators and K order of each dot are identical to the
// existing local F32 tree. Never regroup adjacent router outputs.
#pragma once
#if GGML_F32_STEP==64
NX_ROW_INLINE void nx_pair_acc(nx_weight_sum * sums,const uint8_t * p,
                                __m512 x0,__m512 x1,int which,bool five) {
    ggml_fp16_t halfd;
    memcpy(&halfd,p,2);
    const __m512 d=_mm512_set1_ps(GGML_CPU_FP16_TO_FP32(halfd));
    __m512 shift=_mm512_setzero_ps();
    __m256i q;
    if(five) {
        ggml_fp16_t halfb;
        memcpy(&halfb,p+2,2);
        shift=_mm512_set1_ps(GGML_CPU_FP16_TO_FP32(halfb));
        q=_mm256_or_si256(nx_w_nibbles(p+8),nx_w_bitplane(p+4));
    } else q=_mm256_loadu_si256((const __m256i *)(p+2));
    const __m512 w0=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(q))),d,shift);
    const __m512 w1=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(q,1))),d,shift);
    sums->lane[which]=_mm512_fmadd_ps(w0,x0,sums->lane[which]);
    sums->lane[which+1]=_mm512_fmadd_ps(w1,x1,sums->lane[which+1]);
}
// Direct widening: for Q5_1, expand 16 packed bytes once to dwords;
// their low/high nibbles become the two halves of the original block.
// Q8_0 reads two 16-byte signed halves. Identical FP32 chains and FMA.
NX_ROW_INLINE void nx_band_acc(nx_weight_sum * sums,const uint8_t * p,
                                __m512 x0,__m512 x1,int which,bool five) {
    ggml_fp16_t halfd;
    memcpy(&halfd,p,2);
    const __m512 d=_mm512_set1_ps(GGML_CPU_FP16_TO_FP32(halfd));
    __m512 shift=_mm512_setzero_ps();
    __m512i lo,hi;
    if (five) {
        ggml_fp16_t halfb;
        uint32_t high;
        memcpy(&halfb,p+2,2);
        memcpy(&high,p+4,4);
        shift=_mm512_set1_ps(GGML_CPU_FP16_TO_FP32(halfb));
        const __m512i q=_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(p+8)));
        const __m512i low=_mm512_and_si512(q,_mm512_set1_epi32(15));
        const __m512i upper=_mm512_srli_epi32(q,4);
        lo=_mm512_mask_or_epi32(low,(__mmask16)high,low,_mm512_set1_epi32(16));
        hi=_mm512_mask_or_epi32(upper,(__mmask16)(high>>16),upper,_mm512_set1_epi32(16));
    } else {
        lo=_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(p+2)));
        hi=_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(p+18)));
    }
    const __m512 w0=_mm512_fmadd_ps(_mm512_cvtepi32_ps(lo),d,shift);
    const __m512 w1=_mm512_fmadd_ps(_mm512_cvtepi32_ps(hi),d,shift);
    sums->lane[which]=_mm512_fmadd_ps(w0,x0,sums->lane[which]);
    sums->lane[which+1]=_mm512_fmadd_ps(w1,x1,sums->lane[which+1]);
}
NX_ROW_INLINE void nx_pair_stream(const uint8_t * w, size_t stride, const float * x, float * result,
                                  int n, bool five, bool direct) {
    nx_weight_sum a=NX_WEIGHT_ZERO,b=NX_WEIGHT_ZERO;
    const int block=five?(int)sizeof(block_q5_1):(int)sizeof(block_q8_0);
    for(int k=0;k<n;k+=64,w+=2*block) {
        const __m512 x0=_mm512_loadu_ps(x+k),x1=_mm512_loadu_ps(x+k+16);
        const __m512 x2=_mm512_loadu_ps(x+k+32),x3=_mm512_loadu_ps(x+k+48);
        if (direct) {
            nx_band_acc(&a,w,x0,x1,0,five);
            nx_band_acc(&b,w+stride,x0,x1,0,five);
            nx_band_acc(&a,w+block,x2,x3,2,five);
            nx_band_acc(&b,w+stride+block,x2,x3,2,five);
        } else {
            nx_pair_acc(&a,w,x0,x1,0,five);
            nx_pair_acc(&b,w+stride,x0,x1,0,five);
            nx_pair_acc(&a,w+block,x2,x3,2,five);
            nx_pair_acc(&b,w+stride+block,x2,x3,2,five);
        }
    }
    result[0]=nx_w_reduce(&a);
    result[1]=nx_w_reduce(&b);
}
NX_FACTOR_FN void nx_pair_rows(const uint8_t * w, size_t stride, const float * x, float * y,
                                 int n, int rows, bool five) {
    for(int r=0;r<rows;r+=2) {
        if(r+4<rows) _mm_prefetch((const char *)(w+(r+4)*stride),_MM_HINT_T0);
        if(five) nx_pair_stream(w+r*stride,stride,x,y+r,n,true,false);
        else nx_pair_stream(w+r*stride,stride,x,y+r,n,false,false);
    }
}
NX_FACTOR_FN void nx_band_pair_rows(const uint8_t * w, size_t stride, const float * x, float * y,
                                     int n, int rows, bool five) {
    for(int r=0;r<rows;r+=2) {
        if(r+4<rows) _mm_prefetch((const char *)(w+(r+4)*stride),_MM_HINT_T0);
        if(five) nx_pair_stream(w+r*stride,stride,x,y+r,n,true,true);
        else nx_pair_stream(w+r*stride,stride,x,y+r,n,false,true);
    }
}
#endif
