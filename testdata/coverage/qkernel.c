// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

#include <assert.h>
#include <math.h>
#include "../../csrc/qops.c"
#include "../../csrc/qkernel.c"
#ifdef __ARM_FEATURE_DOTPROD
#include "../../csrc/qkernel_dot_arm64.c"
#endif

int main(void) {
    uint8_t values[64]={0};
    double sums[3];
    int strides[]={16,32,64,18,34};
    for (int i=0;i<5;i++) {
        pairSIMD(sums,values,values,1,strides[i],strides[i]);
        assert(sums[0]==0);
    }
    values[31]=127;
    pairSIMD(sums,values,values,1,32,32);
    assert(isnan(sums[0]) && isnan(sums[1]) && isnan(sums[2]));
    for (int w=4;w<=8;w+=4) {
        int stride=2+4*w;
        uint8_t data[103],*x=data+1;
        double scratch[96];
        float src[96]={0},dst[96],scores[2];
        const row rows[]={{x,3*stride,3*stride},{x,3*stride,3*stride}};
        src[32]=-1;
        src[48]=1;
        src[80]=0x1p-130f;
        qEncodeSIMD(x,src,3,w);
        _Float16 half[96];
        qConvertSIMD(half,x,3,16,w);
        assert(half[32]<-0.99f && half[48]>0.86f);
        qConvertSIMD(x,half,3,w,16);
        qEncodeSIMD(x,src,3,w);
        qDecodeSIMD(dst,x,3,w);
        assert(dst[0]==0 && dst[80]==0);
        assert(dst[32]<-0.99f && dst[48]>0.86f);
        assert(qBatchSIMD(scores,rows,src,2,w,scratch,0));
        assert(qBatchSIMD(scores,rows,src,2,w,0,0));
        assert(qBatchSIMD(scores,rows,src,1,w,0,0));
        assert(scores[0]==scores[1] && scores[0]>1.86f);
        float cosines[2];
        assert(qBatchSIMD(cosines,rows,src,2,w,scratch,0.5));
        assert(qBatchSIMD(cosines,rows,src,1,w,0,0.5));
        assert(cosines[0]==cosines[1] && cosines[0]>0.6);
        assert(qBatchSIMD(cosines,rows,src,2,w,0,2));
        src[32]=1;
        src[48]=-1;
        assert(qBatchSIMD(cosines,rows,src,2,w,scratch,2));
        src[32]=-1;
        src[48]=1;
        uint8_t q4[54],q8[102];
        qEncodeSIMD(q4,src,3,4);
        qEncodeSIMD(q8,src,3,8);
        double mixed[3];
        qReduceSIMD(mixed,q4,q8,3,4,8);
        assert(mixed[0]>1.8);
        qReduceSIMD(mixed,q4,q8,3,4,7);
        assert(mixed[0]>1.8 && mixed[1]>1.75 && mixed[2]>1.9);
#ifdef __ARM_FEATURE_DOTPROD
        qReduceProd(mixed,q4,q8,3,4,8);
        assert(mixed[0]>1.8);
        qReduceProd(mixed,q4,q8,3,4,7);
        assert(mixed[0]>1.8 && mixed[1]>1.75 && mixed[2]>1.9);
#endif
        for (int op=0;op<=6;op++) {
            double result[3]={0};
            qReduceSIMD(result,x,op<3?(const void *)src:x,3,w,op);
            if (op<3) assert((float)result[0]==scores[0]);
            if (op==2) assert(result[2]==2);
            if (op==3 || op==4) assert(result[0]>1.75);
            if (op==4 || op==5) assert(result[1]>1.75);
            if (op==6) assert(result[0]==0);
#ifdef __ARM_FEATURE_DOTPROD
            if (op>=3) {
                double other[3]={0};
                qReduceProd(other,x,x,3,w,op);
                for (int i=0;i<3;i++) assert(other[i]==result[i]);
            }
#endif
        }
        qNormalizeSIMD(dst,x,3,w,.5);
        qAxpySIMD(dst,x,3,w,-.5);
        assert(dst[32]==0);
        qScaleSIMD(x,3,stride,2);
        assert(qExtremaSIMD(dst,x,3,w));
        assert(dst[0]<-1.9f && dst[1]>1.7f);
        assert(isfinite(qSumSIMD(x,3,w)));

        src[33]=INFINITY;
        qEncodeSIMD(x,src,3,w);
        assert(x[stride+1]==0x7e);
        x[1]=0x7c;
        assert(!qExtremaSIMD(dst,x,3,w));
        assert(isnan(qSumSIMD(x,3,w)));
        assert(!qBatchSIMD(scores,rows,src,2,w,scratch,0));
        assert(!qBatchSIMD(scores,rows,src,2,w,0,0));
        assert(!qBatchSIMD(scores,rows,src,1,w,0,0));
    }
}
