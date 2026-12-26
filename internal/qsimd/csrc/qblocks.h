// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

#pragma once
#include <stdint.h>
#ifdef __aarch64__
#include <arm_neon.h>
#else
#include <immintrin.h>
#endif

#define INLINE static inline __attribute__((always_inline))
typedef int8_t codes __attribute__((ext_vector_type(32)));
typedef uint8_t packed __attribute__((ext_vector_type(16)));
typedef int16_t shorts __attribute__((ext_vector_type(16)));
typedef int32_t ints __attribute__((ext_vector_type(16)));

INLINE float scale(const uint8_t *x) {
    _Float16 d;
    __builtin_memcpy(&d,x,2);
    return d;
}

INLINE codes unpack(const uint8_t *x,int w) {
    codes a;
    if (w==4) {
        packed p;
        __builtin_memcpy(&p,x+2,16);
        a.lo=(__typeof__(a.lo))(p&15)-8;
        a.hi=(__typeof__(a.hi))(p>>4)-8;
    } else {
        __builtin_memcpy(&a,x+2,32);
    }
    return a;
}

typedef double wide __attribute__((ext_vector_type(8)));
typedef int32_t parts __attribute__((ext_vector_type(8)));

INLINE double total(wide a) {
    __auto_type u=a.lo+a.hi;
    __auto_type v=u.lo+u.hi;
    return v[0]+v[1];
}

// Borrowed Q8 rows may contain -128. Widen or use signed dot products
// to avoid saturation and negation overflow.
INLINE parts product(codes a,codes b) {
#ifdef __ARM_FEATURE_DOTPROD
    parts p;
    p.lo=vdotq_s32(vdupq_n_s32(0),a.lo,b.lo);
    p.hi=vdotq_s32(vdupq_n_s32(0),a.hi,b.hi);
    return p;
#elif defined(__AVX512BW__)
    __m512i u=_mm512_cvtepi8_epi16((__m256i)a);
    __m512i v=_mm512_cvtepi8_epi16((__m256i)b);
    ints p=(ints)_mm512_madd_epi16(u,v);
    return p.lo+p.hi;
#else
    shorts u=__builtin_convertvector(a.lo,shorts),v=__builtin_convertvector(b.lo,shorts);
    shorts r=__builtin_convertvector(a.hi,shorts),s=__builtin_convertvector(b.hi,shorts);
#ifdef __aarch64__
    ints p=__builtin_convertvector(u*v,ints)+__builtin_convertvector(r*s,ints);
    return p.lo+p.hi;
#else
    __m256i p=_mm256_madd_epi16((__m256i)u,(__m256i)v);
    __m256i q=_mm256_madd_epi16((__m256i)r,(__m256i)s);
    return (parts)p+(parts)q;
#endif
#endif
}

// Eight independent double accumulators avoid per-block horizontal
// reductions on AVX-512. Narrower machines reduce in integer lanes.
#ifdef __AVX512F__
typedef wide acc;
INLINE acc dot(codes x,codes y) {return __builtin_convertvector(product(x,y),wide);}
INLINE double finish(acc x) {return total(x);}
#else
typedef double acc;
INLINE acc dot(codes x,codes y) {return __builtin_reduce_add(product(x,y));}
INLINE double finish(acc x) {return x;}
#endif

// Q4 magnitudes fit in signed bytes. Moving the sign onto b lets
// maddubs combine two products with no saturation. Borrowed Q8 can
// contain -128 and must keep using widening multiplication.
INLINE acc pairDot(codes a, codes b, int w) {
#ifdef __AVX512F__
    if (w==4) {
        __m256i u=_mm256_abs_epi8((__m256i)a);
        __m256i v=_mm256_sign_epi8((__m256i)b,(__m256i)a);
        __m256i pairs=_mm256_maddubs_epi16(u,v);
        return _mm512_cvtepi32_pd(_mm256_madd_epi16(pairs,_mm256_set1_epi16(1)));
    }
#endif
    return dot(a,b);
}

// Interleave the low and high nibbles so each sum of four products
// covers the same i,i+1,i+16,i+17 as the widening kernel.
INLINE codes pairCodes(const uint8_t *p, int w) {
#ifdef __AVX512F__
    if (w==4) {
        __m256i x=_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(p+2)));
        __m256i y=_mm256_or_si256(_mm256_slli_epi16(x,4),x);
        return ((codes)y&15)-8;
    }
#endif
    return unpack(p,w);
}

// Two half scales multiply exactly in float32 (22 significant bits).
// The integer dot adds at most 20 more bits, so even the scaled product
// is exact in double and the accumulation can use FMA.
INLINE void pair(double *out,const uint8_t *x,const uint8_t *y,long n,int w,int yw,int op) {
#ifdef __AVX512F__
    #pragma clang fp contract(fast)
#endif
    acc xy=0,xx=0,yy=0;
    int stride=4*w+2;
    for (long i=0;i<n;i++) {
        // Mixed Q4/Q8 pairs need the ordinary split-half order on both
        // sides. Only same-format Q4 pairs can use interleaved lanes.
        codes a=w==yw?pairCodes(x+i*stride,w):unpack(x+i*stride,w);
        float sx=scale(x+i*stride);
        acc u=0;
        if (op!=3) u=sx*sx*pairDot(a,a,yw);
        if (op==5) {
            xx+=u;
            continue;
        }
        const uint8_t *block=y+i*(4*yw+2);
        codes b=pairCodes(block,yw);
        float sy=scale(block);
        acc d=sx*sy*pairDot(a,b,yw);
        if (op==3) {
            xy+=d;
            continue;
        }
        acc v=sy*sy*pairDot(b,b,yw);
        if (op==6) xy+=(u+v)-2*d;
        else {
            xy+=d;
            xx+=u;
            yy+=v;
        }
    }
    out[0]=finish(xy);
    out[1]=finish(xx);
    out[2]=finish(yy);
}

INLINE void pairs(double *out,const uint8_t *x,const uint8_t *y,long n,int w,int op) {
    if (op==7) pair(out,x,y,n,4,8,4);
    else if (op==8) pair(out,x,y,n,4,8,3);
    else if (op==3) pair(out,x,y,n,w,w,3);
    else if (op==5) pair(out,x,y,n,w,w,5);
#ifdef __AVX512F__
    else if (op==4) pair(out,x,y,n,w,w,4);
    else pair(out,x,y,n,w,w,6);
#else
    else pair(out,x,y,n,w,w,op);
#endif
}
