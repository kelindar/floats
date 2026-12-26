// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

#include "qblocks.h"

typedef float f8 __attribute__((ext_vector_type(8)));

// Normalize multiplies in double. Axpy rounds each float product
// separately, even if alpha*scale would overflow.
INLINE void transform(float *dst,const uint8_t *x,long n,int w,double factor,int add) {
    for (long i=0;i<n;i++,dst+=32,x+=2+4*w) {
        codes a=unpack(x,w);
        float d=scale(x);
        #pragma clang loop unroll(full)
        for (int j=0;j<32;j+=8) {
            __typeof__(a.lo.lo) b;
            __builtin_memcpy(&b,(const uint8_t *)&a+j,8);
            f8 v=__builtin_convertvector(b,f8)*d;
            if (add) {
                f8 u;
                __builtin_memcpy(&u,dst+j,32);
                v=u+v*(float)factor;
            } else {
                v=__builtin_convertvector(__builtin_convertvector(v,wide)*factor,f8);
            }
            __builtin_memcpy(dst+j,&v,32);
        }
    }
}

// gocc: qAxpySIMD(dst unsafe.Pointer, x unsafe.Pointer, n int, w int, alpha float32)
void qAxpySIMD(float *dst,const uint8_t *x,long n,long w,float alpha) {
    if (w==4) transform(dst,x,n,4,alpha,1);
    else transform(dst,x,n,8,alpha,1);
}

// gocc: qNormalizeSIMD(dst unsafe.Pointer, x unsafe.Pointer, n int, w int, inv float64)
void qNormalizeSIMD(float *dst,const uint8_t *x,long n,long w,double inv) {
    if (w==4) transform(dst,x,n,4,inv,0);
    else transform(dst,x,n,8,inv,0);
}

// gocc: qScaleSIMD(x unsafe.Pointer, n int, stride int, factor float32)
void qScaleSIMD(uint8_t *x,long n,long stride,float factor) {
    for (long i=0;i<n;i++,x+=stride) {
        _Float16 d=scale(x)*factor;
        __builtin_memcpy(x,&d,2);
    }
}

// Every term is a multiple of 2^-24. Each block contributes at most
// 32*128*65504 < 2^28 in absolute value. Below 2^29 the running double
// sum is therefore exact even for the original elementwise order.
INLINE double sumCodes(const uint8_t *x,long n,int w) {
    double sum=0;
    for (long i=0;i<n;i++,x+=2+4*w) {
        codes a=unpack(x,w);
        shorts b=__builtin_convertvector(a.lo,shorts)+__builtin_convertvector(a.hi,shorts);
        sum+=scale(x)*(double)__builtin_reduce_add(b);
        if (!(__builtin_fabs(sum)<=0x1p28)) return __builtin_nan("");
    }
    return sum;
}

// gocc: qSumSIMD(x unsafe.Pointer, n int, w int) float64
double qSumSIMD(const uint8_t *x,long n,long w) {
    if (w==4) return sumCodes(x,n,4);
    return sumCodes(x,n,8);
}

// Map finite floats to signed keys so -0 precedes +0. The same
// transformation maps extrema back to their original float bits.
INLINE parts key(parts v) { return v^((v>>31)&0x7fffffff); }
INLINE long extrema(float *out,const uint8_t *x,long n,int w) {
    parts lo=0x7f800000,hi=-0x7f800001;
    for (long i=0;i<n;i++,x+=2+4*w) {
        float d=scale(x);
        if (!__builtin_isfinite(d)) return 0;
        codes a=unpack(x,w);
        __auto_type u=__builtin_elementwise_min(a.lo,a.hi);
        __auto_type v=__builtin_elementwise_max(a.lo,a.hi);
        parts l=key((parts)(d*__builtin_convertvector(__builtin_elementwise_min(u.lo,u.hi),f8)));
        parts h=key((parts)(d*__builtin_convertvector(__builtin_elementwise_max(v.lo,v.hi),f8)));
        lo=__builtin_elementwise_min(lo,__builtin_elementwise_min(l,h));
        hi=__builtin_elementwise_max(hi,__builtin_elementwise_max(l,h));
    }
    out[0]=__builtin_bit_cast(float,key((parts)__builtin_reduce_min(lo))[0]);
    out[1]=__builtin_bit_cast(float,key((parts)__builtin_reduce_max(hi))[0]);
    return 1;
}

// gocc: qExtremaSIMD(out unsafe.Pointer, x unsafe.Pointer, n int, w int) int
long qExtremaSIMD(float *out,const uint8_t *x,long n,long w) {
    if (w==4) return extrema(out,x,n,4);
    return extrema(out,x,n,8);
}
