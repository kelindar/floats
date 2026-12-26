#include <stdint.h>
#ifdef __aarch64__
#include <arm_neon.h>
#else
#include <immintrin.h>
#endif
#include "lanes.h"

#define INLINE static inline __attribute__((always_inline))
