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

// Specialize pairs of loads so FP8 can use all 16 lanes of the
// integer unpacker. The other formats keep their native conversions.
INLINE void loadPair(const void *x,long i,int w,floats8 *a,floats8 *b) {
    if (w==8) {
        halves16 h=expand8x16((const uint8_t*)x+i);
        *a=__builtin_convertvector(h.lo,floats8)*256;
        *b=__builtin_convertvector(h.hi,floats8)*256;
    } else {
        *a=load(x,i,w);
        *b=load(x,i+8,w);
    }
}

// Two independent accumulators allow the next conversion to overlap
// the previous add. Only the last group can contain fewer than 16 values.
INLINE float sumLoop(const void *x, long n, int w, int squares) {
    floats8 lo = 0, hi = 0;
    long i = 0;
    for (; i+16<=n; i+=16) {
        floats8 a,b;
        loadPair(x,i,w,&a,&b);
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
        floats8 a,b,u,v;
        loadPair(x,i,w,&a,&b);
        __builtin_memcpy(&u,y+i,sizeof(u));
        __builtin_memcpy(&v,y+i+8,sizeof(v));
        lo += a*u;
        hi += b*v;
    }
    if (i<n)
        lo += product(x,y,i,w);
    return total(lo+hi);
}

INLINE float distanceLoop(const void *x, const void *y, long n, int w) {
    floats8 lo = 0, hi = 0;
    long i = 0;
    for (; i+16<=n; i+=16) {
        floats8 a,b,u,v;
        loadPair(x,i,w,&a,&b);
        loadPair(y,i,w,&u,&v);
        a -= u;
        b -= v;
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
    long i=0;
    for (; i+16<=n; i+=16) {
        floats8 a,b,u,v;
        loadPair(x,i,w,&a,&b);
        loadPair(y,i,w,&u,&v);
        xy += a*u;
        xx += a*a;
        yy += u*u;
        xy += b*v;
        xx += b*b;
        yy += v*v;
    }
    if (i<n) {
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
    if (w==8) {
        typedef int8_t signedBytes __attribute__((ext_vector_type(16)));
        signedBytes lo=127, hi=-128;
        for (long i=0;i<n;i+=16) {
            signedBytes a;
            const uint8_t *src=(const uint8_t*)x+i;
            if (i+16<=n) {
                __builtin_memcpy(&a,src,16);
            } else {
                __builtin_memcpy(&a,src,8);
                a.hi=a.lo;
            }
            signedBytes key=a^((a>>7)&127);
            lo=__builtin_elementwise_min(lo,key);
            hi=__builtin_elementwise_max(hi,key);
        }
        int a=__builtin_reduce_min(lo),b=__builtin_reduce_max(hi);
        uint8_t codes[8]={a^((a>>7)&127),b^((b>>7)&127)};
        floats8 f=load(codes,0,8);
        out[0]=f[0]; out[1]=f[1];
        return;
    }
    if (w==16) {
        typedef int16_t signedWords __attribute__((ext_vector_type(16)));
        signedWords lo=32767, hi=-32768;
        for (long i=0;i<n;i+=16) {
            signedWords a;
            const uint16_t *src=(const uint16_t*)x+i;
            if (i+16<=n) {
                __builtin_memcpy(&a,src,32);
            } else {
                __builtin_memcpy(&a,src,16);
                a.hi=a.lo;
            }
            signedWords key=a^((a>>15)&32767);
            lo=__builtin_elementwise_min(lo,key);
            hi=__builtin_elementwise_max(hi,key);
        }
        int a=__builtin_reduce_min(lo),b=__builtin_reduce_max(hi);
        uint16_t codes[8]={a^((a>>15)&32767),b^((b>>15)&32767)};
        floats8 f=load(codes,0,16);
        out[0]=f[0]; out[1]=f[1];
        return;
    }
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

// Reuse each query load across four independent Dot32 reductions.
INLINE void flatBatch(float *out,const uint8_t **rows,const float *query,long n,int w) {
    floats8 lo[4]={0},hi[4]={0};
    for (long i=0;i<n;i+=16) {
        floats8 u,v;
        __builtin_memcpy(&u,query+i,sizeof(u));
        __builtin_memcpy(&v,query+i+8,sizeof(v));
        #pragma clang loop unroll(full)
        for (int j=0;j<4;j++) {
            floats8 a,b;
            loadPair(rows[j],i,w,&a,&b);
            lo[j]+=a*u;
            hi[j]+=b*v;
        }
    }
    for (int j=0;j<4;j++) out[j]=total(lo[j]+hi[j]);
}
