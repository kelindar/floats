// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

#include "../../csrc/mixed.h"
#include "single.h"

// gocc: Reduce32(out unsafe.Pointer, x unsafe.Pointer, y unsafe.Pointer, n int, op int)
void Reduce32(double *out,const float *x,const float *y,long n,long op) {
    dispatch32(out,x,y,n,op);
}

// gocc: Scale32(dst unsafe.Pointer, x unsafe.Pointer, n int, factor float64)
void Scale32(float *dst,const float *x,long n,double factor) {
    for (long i=0;i<n;i+=8) {
        wide8 a=__builtin_convertvector(read8(x+i),wide8);
        floats8 v=__builtin_convertvector(a*factor,floats8);
        __builtin_memcpy(dst+i,&v,sizeof(v));
    }
}

// gocc: Axpy32(dst unsafe.Pointer, x unsafe.Pointer, n int, alpha float32)
void Axpy32(float *dst,const float *x,long n,float alpha) {
    for (long i=0;i<n;i+=8) {
        floats8 v=read8(dst+i)+read8(x+i)*alpha;
        __builtin_memcpy(dst+i,&v,sizeof(v));
    }
}

// Signed integer order preserves both signs of zero. NaNs sort beyond
// either infinity and are handled by the caller.
static inline lanes key32(lanes v) { return v^((v>>31)&0x7fffffff); }

// gocc: Extrema32(out unsafe.Pointer, x unsafe.Pointer, n int)
void Extrema32(float *out,const float *x,long n) {
    lanes lo=0x7f800000,hi=-0x7f800001;
    for (long i=0;i<n;i+=8) {
        lanes a=key32((lanes)read8(x+i));
        lo=__builtin_elementwise_min(lo,a);
        hi=__builtin_elementwise_max(hi,a);
    }
    out[0]=__builtin_bit_cast(float,key32((lanes)__builtin_reduce_min(lo))[0]);
    out[1]=__builtin_bit_cast(float,key32((lanes)__builtin_reduce_max(hi))[0]);
}
