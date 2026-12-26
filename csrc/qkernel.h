#include "qblocks.h"

typedef float values __attribute__((ext_vector_type(16)));
typedef unsigned uints __attribute__((ext_vector_type(16)));
typedef float floats __attribute__((ext_vector_type(8)));

// The signed peak in Q4 is the first maximum by magnitude. A zero
// block always starts with a positive zero peak, even for negative zeros.
INLINE float first(const float *x,uints a,uints b,unsigned peak) {
    if (!peak) return 0;
#ifdef __aarch64__
    const uints index={0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
    // Prefer positions in the first half, using 32+lane for nonmatches.
    uints second=32-((uints)(b==peak)&16);
    uints pos=index+((uints)(a!=peak)&second);
    return x[__builtin_reduce_min(pos)];
#elif defined(__AVX512F__)
    unsigned lo=_mm512_cmpeq_epi32_mask((__m512i)a,_mm512_set1_epi32(peak));
    unsigned hi=_mm512_cmpeq_epi32_mask((__m512i)b,_mm512_set1_epi32(peak));
    return x[__builtin_ctz(lo | hi<<16)];
#else
    unsigned lo=_mm256_movemask_ps((__m256)(a.lo==peak));
    unsigned hi=_mm256_movemask_ps((__m256)(a.hi==peak));
    unsigned r=_mm256_movemask_ps((__m256)(b.lo==peak));
    unsigned s=_mm256_movemask_ps((__m256)(b.hi==peak));
    return x[__builtin_ctz(lo | hi<<8 | r<<16 | s<<24)];
#endif
}

INLINE packed quantize(values a,int w) {
    if (w==4) {
        ints v=__builtin_convertvector(a+8.5f,ints);
        return __builtin_convertvector(__builtin_elementwise_min(v,(ints)15),packed);
    }
    // roundf ties away from zero. Adding the predecessor of 0.5
    // keeps the predecessor of 0.5 itself from rounding up to 1.
    values bias=(values)(((uints)a&0x80000000u)|0x3effffffu);
    return __builtin_convertvector(__builtin_convertvector(a+bias,ints),packed);
}

INLINE long encode(uint8_t *dst,const float *x,long n,int w) {
    for (long i=0;i<n;i++,dst+=4*w+2,x+=32) {
        values a,b;
        __builtin_memcpy(&a,x,64);
        __builtin_memcpy(&b,x+16,64);
        uints u=(uints)a&0x7fffffff,v=(uints)b&0x7fffffff;
        unsigned peak=__builtin_reduce_max(__builtin_elementwise_max(u,v));
        if (peak>=0x7f800000u) return 0;
        float d=w==4 ? first(x,u,v,peak)/-8 : __builtin_bit_cast(float,peak)/127;
        float id=d ? 1.0f/d : 0;
        if (__builtin_isinf(id)) id=0;
        _Float16 h=d;
        __builtin_memcpy(dst,&h,2);
        packed lo=quantize(a*id,w),hi=quantize(b*id,w);
        if (w==4) {
            packed p=lo|(hi<<4);
            __builtin_memcpy(dst+2,&p,16);
        } else {
            __builtin_memcpy(dst+2,&lo,16);
            __builtin_memcpy(dst+18,&hi,16);
        }
    }
    return 1;
}

INLINE void decode(float *dst,const uint8_t *x,long n,int w) {
    for (long i=0;i<n;i++,x+=4*w+2,dst+=32) {
        codes a=unpack(x,w);
        float d=scale(x);
        values lo=__builtin_convertvector(a.lo,values)*d,hi=__builtin_convertvector(a.hi,values)*d;
        __builtin_memcpy(dst,&lo,64);
        __builtin_memcpy(dst+16,&hi,64);
    }
}

INLINE wide query(const float *p) {
    floats a;
    __builtin_memcpy(&a,p,32);
    return __builtin_convertvector(a,wide);
}

// Contraction is confined to mixed reductions. In particular, encoding
// must round the product before adding the GGML decision bias.
INLINE wide addBlock(wide sum,codes a,double d,wide p,wide r,wide s,wide t) {
#pragma clang fp contract(fast)
    wide c=__builtin_convertvector(a.lo.lo,wide)*p+__builtin_convertvector(a.lo.hi,wide)*r;
    wide e=__builtin_convertvector(a.hi.lo,wide)*s+__builtin_convertvector(a.hi.hi,wide)*t;
    return sum+(c+e)*d;
}

INLINE double mixed(double *out,const uint8_t *x,const float *q,long n,int w,int op) {
    wide xy=0,yy=0;
    acc xx=0;
    for (long i=0;i<n;i++,x+=4*w+2,q+=32) {
        codes a=unpack(x,w);
        double d=scale(x);
        wide p=query(q),r=query(q+8),s=query(q+16),t=query(q+24);
        xy=addBlock(xy,a,d,p,r,s,t);
        if (op) xx+=dot(a,a)*(d*d);
        if (op==2) yy+=(p*p+r*r)+(s*s+t*t);
    }
    if (op) {
        out[1]=finish(xx);
        out[2]=total(yy);
    }
    return total(xy);
}

INLINE void score(double *out,const uint8_t *x,const void *y,long n,int w,int op) {
    if (op==0) out[0]=mixed(out,x,y,n,w,0);
    else if (op<3) out[0]=mixed(out,x,y,n,w,op);
    else pairs(out,x,y,n,w,op);
}

typedef struct { const uint8_t *data; long len,cap; } row;
INLINE long batch(float *out,const row *rows,const float *q,long n,long count,int w) {
    long i=0;
#ifdef __AVX512F__
    // Q4 benefits from sharing the widened query across two rows.
    // Keep the larger Q8 payloads in a single sequential stream.
    if (w==4) {
        for (;i+1<count;i+=2) {
            wide a=0,b=0;
            const uint8_t *u=rows[i].data,*v=rows[i+1].data;
            for (long j=0;j<n;j++,u+=4*w+2,v+=4*w+2) {
                const float *f=q+j*32;
                wide p=query(f),r=query(f+8),s=query(f+16),t=query(f+24);
                a=addBlock(a,unpack(u,w),scale(u),p,r,s,t);
                b=addBlock(b,unpack(v,w),scale(v),p,r,s,t);
            }
            double x=total(a),y=total(b);
            if (!__builtin_isfinite(x+y)) return 0;
            out[i]=x;
            out[i+1]=y;
        }
    }
#endif
    for (;i<count;i++) {
        double v=mixed(0,rows[i].data,q,n,w,0);
        if (!__builtin_isfinite(v)) return 0;
        out[i]=v;
    }
    return 1;
}
