// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

#include "qkernel.h"

// gocc: Encode(dst unsafe.Pointer, x unsafe.Pointer, n int, w int)
void Encode(uint8_t *dst,const float *x,long n,long w) {
    if (w==4) encode(dst,x,n,4,0);
    else encode(dst,x,n,8,0);
}

// gocc: Decode(dst unsafe.Pointer, x unsafe.Pointer, n int, w int)
void Decode(float *dst,const uint8_t *x,long n,long w) {
    if (w==4) decode(dst,x,n,4,0);
    else decode(dst,x,n,8,0);
}

// gocc: Reduce(out unsafe.Pointer, x unsafe.Pointer, y unsafe.Pointer, n int, w int, op int)
void Reduce(double *out,const uint8_t *x,const void *y,long n,long w,long op) {
    if (w==4) score(out,x,y,n,4,op);
    else score(out,x,y,n,8,op);
}

// gocc: Batch(dst unsafe.Pointer, rows unsafe.Pointer, q unsafe.Pointer, count int, w int, scratch unsafe.Pointer, inv float64) int
long Batch(float *dst,const void *rows,const float *q,long count,long w,double *scratch,double inv) {
    long n=((const row *)rows)->len/(4*w+2);
    if (inv!=0) {
        if (w==4) return batch(dst,rows,q,n,count,4,scratch,inv);
        return batch(dst,rows,q,n,count,8,scratch,inv);
    }
    if (w==4) return batch(dst,rows,q,n,count,4,scratch,0);
    return batch(dst,rows,q,n,count,8,scratch,0);
}

// gocc: Convert(dst unsafe.Pointer, x unsafe.Pointer, n int, dw int, sw int)
void Convert(void *dst,const void *x,long n,long dw,long sw) {
    if (dw==4) encode(dst,x,n,4,1);
    else if (dw==8) encode(dst,x,n,8,1);
    else if (sw==4) decode(dst,x,n,4,1);
    else decode(dst,x,n,8,1);
}

#include "../../csrc/mixed.h"

// Each format has a distinct byte stride for 32 values. Reuse the
// FP dot loaders, undoing their fixed unit scaling before accumulation.
INLINE void pairInput(const uint8_t *p,long stride,bytes32 *peak,wide8 v[4]) {
    double unit;
    if (stride==64) {
        halves16 a,b;
        __builtin_memcpy(&a,p,32);
        __builtin_memcpy(&b,p+32,32);
        v[0]=__builtin_convertvector(a.lo,wide8);
        v[1]=__builtin_convertvector(a.hi,wide8);
        v[2]=__builtin_convertvector(b.lo,wide8);
        v[3]=__builtin_convertvector(b.hi,wide8);
        return;
    }
    if (stride==16 || stride==32) {
        mixedInput(p,peak,stride/4,v,v+1,v+2,v+3);
        unit=stride==16?0.5:256;
    } else {
        codes k=unpack(p,stride==18?4:8);
        v[0]=__builtin_convertvector(k.lo.lo,wide8);
        v[1]=__builtin_convertvector(k.lo.hi,wide8);
        v[2]=__builtin_convertvector(k.hi.lo,wide8);
        v[3]=__builtin_convertvector(k.hi.hi,wide8);
        unit=scale(p);
    }
    #pragma clang loop unroll(full)
    for (int i=0;i<4;i++) v[i]*=unit;
}

// gocc: Pair(out unsafe.Pointer, x unsafe.Pointer, y unsafe.Pointer, n int, sx int, sy int)
void Pair(double *out,const uint8_t *x,const uint8_t *y,long n,long sx,long sy) {
    wide8 xy=0,xx=0,yy=0;
    bytes32 px=0,py=0;
    for (;n>0;n--,x+=sx,y+=sy) {
        wide8 a[4],b[4];
        pairInput(x,sx,&px,a);
        pairInput(y,sy,&py,b);
        #pragma clang loop unroll(full)
        for (int j=0;j<4;j++) {
            xy+=a[j]*b[j];
            xx+=a[j]*a[j];
            yy+=b[j]*b[j];
        }
    }
    // An FP8 NaN on the right must leave the left norm intact.
    double ax=__builtin_reduce_max(px)==127?__builtin_nan(""):1;
    double ay=__builtin_reduce_max(py)==127?__builtin_nan(""):1;
    out[0]=totalWide(&xy)*ax*ay;
    out[1]=totalWide(&xx)*ax;
    out[2]=totalWide(&yy)*ay;
}

// Subtract before squaring to retain small differences between large
// coordinates. A 128-byte right block is 32 uncompressed query values.
// gocc: Distance(out unsafe.Pointer, x unsafe.Pointer, y unsafe.Pointer, n int, sx int, sy int)
void Distance(double *out,const uint8_t *x,const uint8_t *y,long n,long sx,long sy) {
    wide8 sum=0;
    bytes32 peak=0;
    for (;n>0;n--,x+=sx,y+=sy) {
        wide8 a[4],b[4];
        pairInput(x,sx,&peak,a);
        if (sy==128) {
            #pragma clang loop unroll(full)
            for (int j=0;j<4;j++)
                b[j]=query((const float *)y+8*j);
        } else {
            pairInput(y,sy,&peak,b);
        }
        #pragma clang loop unroll(full)
        for (int j=0;j<4;j++) {
            wide8 d=a[j]-b[j];
            sum+=d*d;
        }
    }
    *out=__builtin_reduce_max(peak)==127?__builtin_nan(""):totalWide(&sum);
}
