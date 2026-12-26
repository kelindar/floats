// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

#include <stdint.h>
#ifdef __aarch64__
#include <arm_neon.h>
#else
#include <immintrin.h>
#endif
#include "lanes.h"

#define INLINE static inline __attribute__((always_inline))
typedef int8_t signed16 __attribute__((ext_vector_type(16)));
typedef int16_t shorts __attribute__((ext_vector_type(16)));
typedef _Float16 half8 __attribute__((ext_vector_type(8)));

INLINE bytes16 lookup(bytes16 table, bytes16 ix) {
#ifdef __aarch64__
    return vqtbl1q_u8(table, ix);
#else
    return (bytes16)_mm_shuffle_epi8((__m128i)table, (__m128i)ix);
#endif
}

// E2M1 values multiplied by two are small signed integers. Products of
// corresponding high and low nibbles fit in a signed 16-bit lane.
static const bytes16 magnitudes = {0,1,2,3,4,6,8,12,0,1,2,3,4,6,8,12};
static const bytes16 signedUnits = {0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};

INLINE signed16 units(bytes16 ix) {
    return (signed16)lookup(signedUnits, ix);
}

INLINE float asFloat(uint32_t bits) {
    float f;
    __builtin_memcpy(&f,&bits,4);
    return f;
}
