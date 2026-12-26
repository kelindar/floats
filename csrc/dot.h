#include <stdint.h>
#ifdef __aarch64__
#include <arm_neon.h>
#else
#include <immintrin.h>
#endif
#include "lanes.h"

#define INLINE static inline __attribute__((always_inline))
typedef uint8_t bytes16 __attribute__((ext_vector_type(16)));
typedef int8_t signed16 __attribute__((ext_vector_type(16)));
typedef int16_t shorts __attribute__((ext_vector_type(16)));
typedef uint16_t words __attribute__((ext_vector_type(8)));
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

// All E8M0 powers and their products fit in a normal double, including
// code zero. Convert the biased exponent directly to avoid float overflow.
INLINE double power(int exponent) {
    uint64_t bits = (uint64_t)(exponent+1023)<<52;
    double v;
    __builtin_memcpy(&v,&bits,8);
    return v;
}

// A significand strictly above 1.8125 carries into the exponent. This
// corresponds to 7.25 in E2M1 or 464 in E4M3FN units. Never raise the
// largest finite float32 binade, where the new peak could round to 2^128.
INLINE int mxExponent(uint32_t bits,int w) {
    int exp=(bits+0x17ffff)>>23;
    if (exp>254) exp=254;
    int e=exp-(w==4 ? 2 : 8);
    return e<0 ? 0 : e;
}
