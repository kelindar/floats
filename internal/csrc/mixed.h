// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

#include "dot.h"

INLINE shorts wideUnits(bytes16 ix) {
    return __builtin_convertvector(units(ix), shorts);
}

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
// Broadcast sixteen packed values and shift one nibble per lane into
// place. VPERMI2PD ignores all but the low four bits of each index.
INLINE wide8 unitLookup(uint64_t raw,int shift) {
    __m512d lo=_mm512_setr_pd(0,1,2,3,4,6,8,12);
    __m512d hi=_mm512_setr_pd(-0.,-1,-2,-3,-4,-6,-8,-12);
    __m512i offsets=_mm512_setr_epi64(0,4,8,12,16,20,24,28)+_mm512_set1_epi64(shift);
    __m512i ix=_mm512_srlv_epi64(_mm512_set1_epi64(raw),offsets);
    return (wide8)_mm512_permutex2var_pd(lo,ix,hi);
}

INLINE void loadMixed4(const uint8_t *x,wide8 *a,wide8 *b,wide8 *c,wide8 *d) {
    uint64_t raw[2];
    __builtin_memcpy(raw,x,16);
    *a=unitLookup(raw[0],0);
    *b=unitLookup(raw[0],32);
    *c=unitLookup(raw[1],0);
    *d=unitLookup(raw[1],32);
}
#elif defined(__aarch64__)
// All signed half-units have exact binary64 representations with
// only the most significant two bytes populated. Look up both bytes
// separately and widen with zero-filled shifts.
INLINE void expandPairs(uint16x8_t pairs,wide8 *out) {
    uint32x4_t lo=vshll_n_u16(vget_low_u16(pairs),16);
    uint32x4_t hi=vshll_high_n_u16(pairs,16);
    out->lo.lo=vreinterpretq_f64_u64(vshll_n_u32(vget_low_u32(lo),32));
    out->lo.hi=vreinterpretq_f64_u64(vshll_high_n_u32(lo,32));
    out->hi.lo=vreinterpretq_f64_u64(vshll_n_u32(vget_low_u32(hi),32));
    out->hi.hi=vreinterpretq_f64_u64(vshll_high_n_u32(hi,32));
}

INLINE void expandCodes(bytes16 codes,wide8 *a,wide8 *b) {
    // Binary64 prefix bytes for +/-{0,1,2,3,4,6,8,12}, low byte first.
    const bytes16 low={0,0xf0,0,8,16,24,32,40,0,0xf0,0,8,16,24,32,40};
    const bytes16 high={0,63,64,64,64,64,64,64,128,191,192,192,192,192,192,192};
    bytes16 u=lookup(low,codes),v=lookup(high,codes);
    expandPairs(vreinterpretq_u16_u8(vzip1q_u8(u,v)),a);
    expandPairs(vreinterpretq_u16_u8(vzip2q_u8(u,v)),b);
}

INLINE void loadMixed4(const uint8_t *x,wide8 *a,wide8 *b,wide8 *c,wide8 *d) {
    bytes16 packed=vld1q_u8(x),lo=packed&15,hi=packed>>4;
    expandCodes(vzip1q_u8(lo,hi),a,b);
    expandCodes(vzip2q_u8(lo,hi),c,d);
}
#else
// Interleave the high and low nibbles while still in bytes, then
// widen the exact half-units directly.
INLINE void loadMixed4(const uint8_t *x,wide8 *a,wide8 *b,wide8 *c,wide8 *d) {
    bytes16 packed;
    __builtin_memcpy(&packed,x,16);
    signed16 lo=units(packed&15), hi=units(packed>>4);
    signed16 first=__builtin_shufflevector(lo,hi,0,16,1,17,2,18,3,19,4,20,5,21,6,22,7,23);
    signed16 last=__builtin_shufflevector(lo,hi,8,24,9,25,10,26,11,27,12,28,13,29,14,30,15,31);
    *a=__builtin_convertvector(first.lo,wide8);
    *b=__builtin_convertvector(first.hi,wide8);
    *c=__builtin_convertvector(last.lo,wide8);
    *d=__builtin_convertvector(last.hi,wide8);
}
#endif

INLINE double totalWide(const wide8 *v) {
    __auto_type four = v->lo+v->hi;
    __auto_type two = four.lo+four.hi;
    return two[0]+two[1];
}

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
