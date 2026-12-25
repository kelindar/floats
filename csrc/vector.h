// Clang specializes these loops for each storage width. All calls receive a
// positive multiple of eight. The Go caller handles tails and edge cases.
#define INLINE static inline __attribute__((always_inline))

INLINE floats8 load(const void *p, long i, int w) {
    floats8 v;
    if (w == 16) {
        __auto_type h = load16((const uint16_t*)p+i);
        __builtin_memcpy(&v, &h, sizeof(v));
    } else if (w == 8) {
        __auto_type h = scaled8((const uint8_t*)p+i);
        __builtin_memcpy(&v, &h, sizeof(v));
        v *= 256;
    } else {
        __auto_type h = load4((const uint8_t*)p+i);
        __builtin_memcpy(&v, &h, sizeof(v));
    }
    return v;
}

INLINE float total(floats8 v) {
#ifdef __aarch64__
    float32x4x2_t h;
    __builtin_memcpy(&h, &v, sizeof(v));
    return vaddvq_f32(vaddq_f32(h.val[0], h.val[1]));
#else
    return reduce(v);
#endif
}

// Two independent accumulators allow the next conversion to overlap
// the previous add. Only the last group can contain fewer than 16 values.
INLINE float sumLoop(const void *x, long n, int w, int squares) {
    floats8 lo = 0, hi = 0;
    long i = 0;
    for (; i+16<=n; i+=16) {
        floats8 a = load(x,i,w), b = load(x,i+8,w);
        lo += squares ? a*a : a;
        hi += squares ? b*b : b;
    }
    if (i<n) {
        floats8 a = load(x,i,w);
        lo += squares ? a*a : a;
    }
    return total(lo+hi);
}

INLINE floats8 product(const void *x, const float *y, long i, int w) {
    floats8 b;
    __builtin_memcpy(&b, y+i, sizeof(b));
    return load(x,i,w)*b;
}

INLINE float dot32Loop(const void *x, const float *y, long n, int w) {
    floats8 lo = 0, hi = 0;
    long i = 0;
    for (; i+16<=n; i+=16) {
        lo += product(x,y,i,w);
        hi += product(x,y,i+8,w);
    }
    if (i<n)
        lo += product(x,y,i,w);
    return total(lo+hi);
}

INLINE float distanceLoop(const void *x, const void *y, long n, int w) {
    floats8 lo = 0, hi = 0;
    long i = 0;
    for (; i+16<=n; i+=16) {
        floats8 a = load(x,i,w) - load(y,i,w);
        floats8 b = load(x,i+8,w) - load(y,i+8,w);
        lo += a*a;
        hi += b*b;
    }
    if (i<n) {
        floats8 d = load(x,i,w) - load(y,i,w);
        lo += d*d;
    }
    return total(lo+hi);
}

INLINE void cosineLoop(float *out, const void *x, const void *y, long n, int w) {
    floats8 xy = 0, xx = 0, yy = 0;
    for (long i=0; i<n; i+=8) {
        floats8 a = load(x,i,w), b = load(y,i,w);
        xy += a*b;
        xx += a*a;
        yy += b*b;
    }
    out[0] = total(xy);
    out[1] = total(xx);
    out[2] = total(yy);
}

// Transform float bits into signed integer keys. Negative zero sorts
// before positive zero, and any NaN will land at one of the two extremes.
INLINE void minmaxLoop(float *out, const void *x, long n, int w) {
    lanes lo = 0x7fffffff, hi = -2147483647-1;
    for (long i=0; i<n; i+=8) {
        lanes bits = (lanes)load(x,i,w);
        lanes key = bits ^ ((bits >> 31) & 0x7fffffff);
        lo = __builtin_elementwise_min(lo,key);
        hi = __builtin_elementwise_max(hi,key);
    }
    int a = __builtin_reduce_min(lo), b = __builtin_reduce_max(hi);
    a ^= (a >> 31) & 0x7fffffff;
    b ^= (b >> 31) & 0x7fffffff;
    __builtin_memcpy(out, &a, sizeof(a));
    __builtin_memcpy(out+1, &b, sizeof(b));
}

INLINE void scaleLoop(void *dst, const void *src, long n, float factor, int w, int wide) {
    for (long i=0; i<n; i+=8) {
        floats8 v = load(src,i,w) * factor;
        if (wide) {
            __builtin_memcpy((float*)dst+i, &v, sizeof(v));
        } else if (w == 16) {
            typedef _Float16 halves __attribute__((ext_vector_type(8)));
            halves h = __builtin_convertvector(v, halves);
            __builtin_memcpy((uint16_t*)dst+i, &h, sizeof(h));
        } else {
            float values[8];
            __builtin_memcpy(values, &v, sizeof(v));
            if (w == 4)
                narrow((uint8_t*)dst+i, values, 8, 4, 1, 126, 7, 0, 0x1p22f);
            else
                narrow((uint8_t*)dst+i, values, 8, 8, 3, 120, 126, 127, 0x1p14f);
        }
    }
}
