#include "lm_base.h"

// The polynomials choose a candidate cut, never a reconstructed value.
// On the clamped domains both real polynomials increase strictly.
// At cut j the result is in [j+0.26,j+0.74], even after rounding. For
// an input between cuts j and j+1 either cut suffices. One comparison
// against the original normalized float resolves the index and ties.
INLINE __m128i encode4(__m512 v,__m512 cuts) {
    __m512 x=_mm512_min_ps(_mm512_max_ps(v,_mm512_set1_ps(-2.5f)),_mm512_set1_ps(2.5f));
    __m512 y=7.5f+x*(3.8f-0.15f*(x*x));
    __m512i j=_mm512_cvttps_epi32(y);
    __m512 c=_mm512_permutexvar_ps(j,cuts);
    __mmask16 above=_mm512_cmp_ps_mask(v,c,_CMP_GT_OQ);
    return _mm512_cvtepi32_epi8(_mm512_mask_add_epi32(j,above,j,_mm512_set1_epi32(1)));
}

INLINE __m128i encode8(__m512 v,const float *cuts) {
    __m512 x=_mm512_min_ps(_mm512_abs_ps(v),_mm512_set1_ps(4.4f));
    __m512 y=(((0.3287f*x-2.473f)*x-2.82f)*x+61.25f)*x+0.28f;
    __m512i j=_mm512_cvttps_epi32(y);

    // Permute the 128 nonnegative cuts in four 32-entry groups.
    __m512 c=_mm512_permutex2var_ps(_mm512_loadu_ps(cuts),j,_mm512_loadu_ps(cuts+16));
    #pragma clang loop unroll(full)
    for (int i=32;i<128;i+=32) {
        __m512 z=_mm512_permutex2var_ps(_mm512_loadu_ps(cuts+i),j,_mm512_loadu_ps(cuts+i+16));
        c=_mm512_mask_mov_ps(c,_mm512_cmpge_epi32_mask(j,_mm512_set1_epi32(i)),z);
    }

    // Restore the sign on both the cut and its offset from the center.
    __mmask16 neg=_mm512_cmp_ps_mask(v,_mm512_setzero_ps(),_CMP_LT_OQ);
    c=_mm512_mask_sub_ps(c,neg,_mm512_setzero_ps(),c);
    j=_mm512_mask_sub_epi32(j,neg,_mm512_setzero_si512(),j);
    __mmask16 above=_mm512_cmp_ps_mask(v,c,_CMP_GT_OQ);
    j=_mm512_add_epi32(j,_mm512_set1_epi32(127));
    return _mm512_cvtepi32_epi8(_mm512_mask_add_epi32(j,above,j,_mm512_set1_epi32(1)));
}

// gocc: lmEncodeWide(dst unsafe.Pointer, src unsafe.Pointer, table unsafe.Pointer, n int, scale float32, w int)
void lmEncodeWide(uint8_t *restrict dst,const float *src,const float *table,long n,float scale,long w) {
    __m512 s=_mm512_set1_ps(scale);
    if (w==4) {
        __m512 cuts=_mm512_maskz_loadu_ps(0x7fff,table);
        for (long i=0;i<n;i+=16) {
            __m128i a=encode4(_mm512_loadu_ps(src+i)/s,cuts);
            __m128i pairs=_mm_maddubs_epi16(a,_mm_set1_epi16(0x1001));
            _mm_storel_epi64((__m128i*)(dst+i/2),_mm_packus_epi16(pairs,pairs));
        }
    } else {
        for (long i=0;i<n;i+=16) {
            __m128i a=encode8(_mm512_loadu_ps(src+i)/s,table);
            _mm_storeu_si128((__m128i*)(dst+i),a);
        }
    }
}
