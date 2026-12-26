#pragma once
#include "lm_base.h"

#ifdef __AVX512F__
#define LM_LANES 16
#else
#define LM_LANES 8
#endif

typedef float lmValues __attribute__((ext_vector_type(LM_LANES)));
typedef double lmSums __attribute__((ext_vector_type(LM_LANES)));

INLINE double lmTotal(const lmSums *v) {
#if LM_LANES == 16
    __auto_type eight=v->lo+v->hi;
#else
    __auto_type eight=*v;
#endif
    __auto_type four=eight.lo+eight.hi;
    __auto_type two=four.lo+four.hi;
    return two[0]+two[1];
}
