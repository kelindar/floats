// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

#include "../../csrc/dot.h"

// SDOT multiplies four pairs of signed bytes into each 32-bit lane.
// Keep low and high nibbles separate so neither input needs interleaving.
INLINE void dot32Units(const uint8_t *x,const uint8_t *y,int32x4_t *lo,int32x4_t *hi) {
    bytes16 a=vld1q_u8(x), b=vld1q_u8(y);
    *lo=vdotq_s32(*lo,units(a&15),units(b&15));
    *hi=vdotq_s32(*hi,units(a>>4),units(b>>4));
}

// gocc: PackedDotProd(x unsafe.Pointer, y unsafe.Pointer, n int) float64
double PackedDotProd(const uint8_t *x,const uint8_t *y,long n) {
    int64_t sum=0;
    // Even the horizontal sum is bounded by 2^23 * 144 < INT32_MAX.
    while (n>0) {
        long count=n<(1<<23) ? n : (1<<23);
        // Independent accumulators keep consecutive SDOTs off the same dependency chain.
        int32x4_t lo=vdupq_n_s32(0), hi=lo;
        for (long i=0;i<count;i+=32)
            dot32Units(x+i/2,y+i/2,&lo,&hi);
        sum+=vaddvq_s32(lo+hi);
        n-=count;
        x+=count/2;
        y+=count/2;
    }
    return sum*0.25;
}

// gocc: PackedCosineProd(out unsafe.Pointer, x unsafe.Pointer, y unsafe.Pointer, n int)
void PackedCosineProd(double *out,const uint8_t *x,const uint8_t *y,long n) {
    int32x4_t xy=vdupq_n_s32(0),xx=xy,yy=xy;
    for (long i=0;i<n;i+=32) {
        bytes16 a=vld1q_u8(x+i/2),b=vld1q_u8(y+i/2);
        signed16 u=units(a&15),v=units(b&15),s=units(a>>4),t=units(b>>4);
        xy=vdotq_s32(vdotq_s32(xy,u,v),s,t);
        xx=vdotq_s32(vdotq_s32(xx,u,u),s,s);
        yy=vdotq_s32(vdotq_s32(yy,v,v),t,t);
    }
    out[0]=vaddvq_s32(xy)*0.25;
    out[1]=vaddvq_s32(xx)*0.25;
    out[2]=vaddvq_s32(yy)*0.25;
}
