// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

#include "../../csrc/mixed.h"

// Reduce horizontally once per row instead of once per block.
INLINE void searchLoop(double *out,const uint8_t *x,
                       const float *y,long blocks,int w,int cosine) {
    bytes32 peak=0;
    wide8 xy=0,xx=0,yy=0;
    for (long i=0;i<blocks;i++,x+=4*w,y+=32) {
        wide8 v[4];
        if (w==16) {
            for (int j=0;j<4;j++) {
                half8 h;
                __builtin_memcpy(&h,x+16*j,16);
                v[j]=__builtin_convertvector(h,wide8);
            }
        } else {
            mixedInput(x,&peak,w,&v[0],&v[1],&v[2],&v[3]);
        }
        wide8 first=__builtin_convertvector(read8(y),wide8);
        wide8 dot=v[0]*first,squares=v[0]*v[0],query=first*first;
        #pragma clang loop unroll(full)
        for (int j=1;j<4;j++) {
            wide8 q=__builtin_convertvector(read8(y+8*j),wide8);
            dot+=v[j]*q;
            squares+=v[j]*v[j];
            if (cosine) query+=q*q;
        }
        xy+=dot;
        xx+=squares;
        if (cosine) yy+=query;
    }
    double unit=w==4 ? 0.5 : (w==8 ? 256 : 1);
    if (__builtin_reduce_max(peak)==127) unit=asFloat(0x7fc00000);
    out[0]=totalWide(&xy)*unit;
    out[1]=totalWide(&xx)*(unit*unit);
    out[2]=totalWide(&yy);
}
