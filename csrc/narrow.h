typedef float floats8 __attribute__((ext_vector_type(8)));
typedef int lanes __attribute__((ext_vector_type(8)));
typedef uint8_t bytes8 __attribute__((ext_vector_type(8), aligned(1)));

// Mirror New4 and New8 using lane-wise integer comparisons, including NaN.
static inline void narrow(uint8_t *dst, const float *src, long n, int width,
                          int mantissa, int bias, int max, int nan, float magic) {
    int shift = 23 - mantissa;
    for (long i=0; i<n; i+=8) {
        lanes bits;
        __builtin_memcpy(&bits, src+i, sizeof(bits));
        lanes a = bits & 0x7fffffff;
        lanes sign = (bits >> (32-width)) & (1 << (width-1));
        lanes normal = (a - (bias<<23) + (1<<(shift-1)) - 1 + ((a>>shift)&1)) >> shift;
        lanes small = (lanes)((floats8)a + magic);
        normal = __builtin_elementwise_min(normal,(lanes)max);
        lanes sub = a < ((bias+1)<<23);
        lanes value = (small & sub) | (normal & ~sub);
        // NaNs already saturate to max. Toggle only the differing bits
        // (all three in E2M1, just the low bit in E4M3FN).
        value ^= (a > 0x7f800000) & (max ^ nan);
        *(bytes8*)(dst+i) = __builtin_convertvector(value | sign, bytes8);
    }
}

