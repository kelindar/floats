// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

#include "../../csrc/lanes.h"

#ifdef NARROW_WIDE
typedef int narrowInts __attribute__((ext_vector_type(16)));
typedef float narrowFloats __attribute__((ext_vector_type(16)));
#else
typedef lanes narrowInts;
typedef floats8 narrowFloats;
#endif

// Mirror New4 and New8 using lane-wise integer comparisons, including NaN.
static inline narrowInts narrowLanes(narrowInts bits,int width,int mantissa,int bias,
                                int max,int nan,float magic) {
    int shift = 23 - mantissa;
    narrowInts a = bits & 0x7fffffff;
    narrowInts sign = (bits >> (32-width)) & (1 << (width-1));
    narrowInts normal = (a - (bias<<23) + (1<<(shift-1)) - 1 + ((a>>shift)&1)) >> shift;
    narrowInts small = (narrowInts)((narrowFloats)a + magic);
    normal = __builtin_elementwise_min(normal,(narrowInts)max);
    narrowInts sub = a < ((bias+1)<<23);
    narrowInts value = (small & sub) | (normal & ~sub);
    // NaNs already saturate to max. Toggle only the differing bits
    // (all three in E2M1, just the low bit in E4M3FN).
    value ^= (a > 0x7f800000) & (max ^ nan);
    return value | sign;
}

#ifndef NARROW_WIDE
static inline void narrow(uint8_t *dst, const float *src, long n, int width,
                          int mantissa, int bias, int max, int nan, float magic) {
    for (long i=0; i<n; i+=8) {
        lanes bits;
        __builtin_memcpy(&bits, src+i, sizeof(bits));
        lanes q=narrowLanes(bits,width,mantissa,bias,max,nan,magic);
        *(bytes8*)(dst+i) = __builtin_convertvector(q,bytes8);
    }
}
#endif
