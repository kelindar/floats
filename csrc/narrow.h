#include "lanes.h"

// Mirror New4 and New8 using lane-wise integer comparisons, including NaN.
// Only the low byte of each lane is significant. MX encoding has
// already rejected any nonfinite block before reaching this step.
static inline lanes narrowLanes(lanes bits,int width,int mantissa,int bias,
                                int max,int nan,float magic,int finite) {
    int shift = 23 - mantissa;
    lanes a = bits & 0x7fffffff;
    lanes sign = (bits >> (32-width)) & (1 << (width-1));
    lanes normal = (a - (bias<<23) + (1<<(shift-1)) - 1 + ((a>>shift)&1)) >> shift;
    lanes small = (lanes)((floats8)a + magic);
    normal = __builtin_elementwise_min(normal,(lanes)max);
    lanes sub = a < ((bias+1)<<23);
    lanes value = (small & sub) | (normal & ~sub);
    // NaNs already saturate to max. Toggle only the differing bits
    // (all three in E2M1, just the low bit in E4M3FN).
    if (!finite) value ^= (a > 0x7f800000) & (max ^ nan);
    return value | sign;
}

static inline void narrow(uint8_t *dst, const float *src, long n, int width,
                          int mantissa, int bias, int max, int nan, float magic) {
    for (long i=0; i<n; i+=8) {
        lanes bits;
        __builtin_memcpy(&bits, src+i, sizeof(bits));
        lanes q=narrowLanes(bits,width,mantissa,bias,max,nan,magic,0);
        *(bytes8*)(dst+i) = __builtin_convertvector(q,bytes8);
    }
}
