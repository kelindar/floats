#include "dot.h"

INLINE shorts wideUnits(bytes16 ix) {
    return __builtin_convertvector(units(ix), shorts);
}

#ifndef __aarch64__
INLINE int block4(const uint8_t *x, const uint8_t *y) {
    // VPMADDWD sums adjacent products directly into 32-bit lanes.
    bytes16 a,b;
    __builtin_memcpy(&a,x,16);
    __builtin_memcpy(&b,y,16);
    lanes lo = (lanes)_mm256_madd_epi16((__m256i)wideUnits(a&15),(__m256i)wideUnits(b&15));
    lanes hi = (lanes)_mm256_madd_epi16((__m256i)wideUnits(a>>4),(__m256i)wideUnits(b>>4));
    return __builtin_reduce_add(lo+hi);
}
#endif

INLINE floats8 read8(const float *src) {
    floats8 v;
    __builtin_memcpy(&v,src,sizeof(v));
    return v;
}

// For reductions any E4M3FN NaN invalidates the whole result. Keep
// the largest magnitude byte and check it once after the loop.
typedef uint8_t bytes32 __attribute__((ext_vector_type(32)));
INLINE void dotInput8(const uint8_t *src,bytes32 *peak,halves16 *a,halves16 *b) {
    typedef uint16_t bits16 __attribute__((ext_vector_type(16)));
    bytes32 x;
    __builtin_memcpy(&x,src,32);
    *peak=__builtin_elementwise_max(*peak,x&127);
    bits16 lo=__builtin_convertvector((signed16)x.lo,bits16);
    bits16 hi=__builtin_convertvector((signed16)x.hi,bits16);
    *a=(halves16)((lo<<7)&0xbfff);
    *b=(halves16)((hi<<7)&0xbfff);
}

typedef double wide8 __attribute__((ext_vector_type(8)));

#ifdef __AVX512F__
// VPERMI2PD uses only the low nibble of each index. Two registers
// cover all sixteen signed E2M1 half-units, including negative zero.
INLINE wide8 unitLookup(__m128i codes) {
    __m512d lo=_mm512_setr_pd(0,1,2,3,4,6,8,12);
    __m512d hi=_mm512_setr_pd(-0.,-1,-2,-3,-4,-6,-8,-12);
    return (wide8)_mm512_permutex2var_pd(lo,_mm512_cvtepu8_epi64(codes),hi);
}

INLINE void loadMixed4(const uint8_t *x,wide8 *a,wide8 *b,wide8 *c,wide8 *d) {
    __m128i packed=_mm_loadu_si128((const __m128i *)x);
    __m128i high=_mm_srli_epi16(packed,4);
    __m128i first=_mm_unpacklo_epi8(packed,high);
    __m128i last=_mm_unpackhi_epi8(packed,high);
    *a=unitLookup(first);
    *b=unitLookup(_mm_srli_si128(first,8));
    *c=unitLookup(last);
    *d=unitLookup(_mm_srli_si128(last,8));
}
#else
typedef int8_t signed8 __attribute__((ext_vector_type(8)));
INLINE void widenUnits(signed8 x,wide8 *out) {
#ifdef __aarch64__
    int16x8_t a=vmovl_s8(x);
    int32x4_t lo=vmovl_s16(vget_low_s16(a));
    int32x4_t hi=vmovl_high_s16(a);
    out->lo.lo=vcvtq_f64_s64(vmovl_s32(vget_low_s32(lo)));
    out->lo.hi=vcvtq_f64_s64(vmovl_high_s32(lo));
    out->hi.lo=vcvtq_f64_s64(vmovl_s32(vget_low_s32(hi)));
    out->hi.hi=vcvtq_f64_s64(vmovl_high_s32(hi));
#else
    *out=__builtin_convertvector(x,wide8);
#endif
}

// Interleave the high and low nibbles while still in bytes, then
// widen the exact half-units directly.
INLINE void loadMixed4(const uint8_t *x,wide8 *a,wide8 *b,wide8 *c,wide8 *d) {
    bytes16 packed;
    __builtin_memcpy(&packed,x,16);
    signed16 lo=units(packed&15), hi=units(packed>>4);
    signed16 first=__builtin_shufflevector(lo,hi,0,16,1,17,2,18,3,19,4,20,5,21,6,22,7,23);
    signed16 last=__builtin_shufflevector(lo,hi,8,24,9,25,10,26,11,27,12,28,13,29,14,30,15,31);
    widenUnits(first.lo,a);
    widenUnits(first.hi,b);
    widenUnits(last.lo,c);
    widenUnits(last.hi,d);
}
#endif

INLINE double totalWide(const wide8 *v) {
    __auto_type four = v->lo+v->hi;
    __auto_type two = four.lo+four.hi;
    return two[0]+two[1];
}

// Queries span the full float32 range. Widen before multiplying so
// a small block scale can bring large products back into range.
INLINE void mixedInput(const uint8_t *x,bytes32 *peak,int w,wide8 *a,wide8 *b,wide8 *c,wide8 *d) {
    if (w==4) {
        loadMixed4(x,a,b,c,d);
    } else {
        halves16 first,last;
        dotInput8(x,peak,&first,&last);
        *a=__builtin_convertvector(first.lo,wide8);
        *b=__builtin_convertvector(first.hi,wide8);
        *c=__builtin_convertvector(last.lo,wide8);
        *d=__builtin_convertvector(last.hi,wide8);
    }
}

INLINE float mixedDot(const uint8_t *x,const uint8_t *sx,const float *y,long blocks,int w) {
    bytes32 peak=0;
    double sum=0;
    for (long i=0;i<blocks;i++) {
        if (sx[i]==255) return asFloat(0x7fc00000);
        wide8 a,b,c,d;
        mixedInput(x,&peak,w,&a,&b,&c,&d);
        wide8 partial=a*__builtin_convertvector(read8(y),wide8);
        partial+=b*__builtin_convertvector(read8(y+8),wide8);
        partial+=c*__builtin_convertvector(read8(y+16),wide8);
        partial+=d*__builtin_convertvector(read8(y+24),wide8);
        // FP4 units are doubled, FP8 halves are divided by 256.
        sum += totalWide(&partial)*power(sx[i]-(w==4 ? 128 : 119));
        x+=w*4;
        y+=32;
    }
    if (__builtin_reduce_max(peak)==127) return asFloat(0x7fc00000);
    return sum;
}

// Widen the query once per block, including when scoring multiple rows.
INLINE double mixedBlock(const uint8_t *x,uint8_t scale,bytes32 *peak,int w,
                         const wide8 *q) {
    wide8 a,b,c,d;
    mixedInput(x,peak,w,&a,&b,&c,&d);
    wide8 partial=a*q[0];
    partial+=b*q[1];
    partial+=c*q[2];
    partial+=d*q[3];
    // FP4 units are doubled, FP8 halves are divided by 256.
    return totalWide(&partial)*power(scale-(w==4 ? 128 : 119));
}

INLINE void scoreMixed(float *out,const uint8_t **rows,const uint8_t **scales,
                       const float *y,long blocks,int w) {
    bytes32 peak[4]={0};
    double sum[4]={0};
    for (long i=0;i<blocks;i++,y+=32) {
        wide8 q[4];
        for (int k=0;k<4;k++) q[k]=__builtin_convertvector(read8(y+8*k),wide8);
        #pragma clang loop unroll(full)
        for (int j=0;j<4;j++) {
            uint8_t scale=scales[j][i];
            // A reserved scale poisons only its own result.
            if (scale==255) sum[j]=asFloat(0x7fc00000);
            sum[j]+=mixedBlock(rows[j]+i*w*4,scale,&peak[j],w,q);
        }
    }
    for (int j=0;j<4;j++) {
        if (__builtin_reduce_max(peak[j])==127) sum[j]=asFloat(0x7fc00000);
        out[j]=sum[j];
    }
}
