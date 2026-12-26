// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

#include <assert.h>
#include <math.h>
#include "../../internal/qsimd/csrc/qops.c"
#include "../../internal/qsimd/csrc/qkernel.c"
#ifdef __ARM_FEATURE_DOTPROD
#include "../../internal/qsimd/csrc/qkernel_dot_arm64.c"
#endif

int main(void) {
    uint8_t values[64]={0};
    double sums[3];
    float query32[32]={3};
    int strides[]={16,32,64,18,34};
    for (int i=0;i<5;i++) {
        Pair(sums,values,values,1,strides[i],strides[i]);
        assert(sums[0]==0);
        Distance(sums,values,values,1,strides[i],strides[i]);
        assert(sums[0]==0);
        Distance(sums,values,(uint8_t*)query32,1,strides[i],128);
        assert(sums[0]==9);
    }
    values[31]=127;
    Distance(sums,values,values,1,32,16);
    assert(isnan(sums[0]));
    Pair(sums,values,values,1,32,32);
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
        Encode(x,src,3,w);
        _Float16 half[96];
        Convert(half,x,3,16,w);
        assert(half[32]<-0.99f && half[48]>0.86f);
        Convert(x,half,3,w,16);
        Encode(x,src,3,w);
        Decode(dst,x,3,w);
        assert(dst[0]==0 && dst[80]==0);
        assert(dst[32]<-0.99f && dst[48]>0.86f);
        assert(Batch(scores,rows,src,2,w,scratch,0));
        assert(Batch(scores,rows,src,2,w,0,0));
        assert(Batch(scores,rows,src,1,w,0,0));
        assert(scores[0]==scores[1] && scores[0]>1.86f);
        float cosines[2];
        // Five blocks exercise both the unrolled loop and a tail.
        uint8_t pair[2*5*34];
        double tmp[160];
        float q[160]={1};
        Encode(pair,q,5,w);
        int len=5*stride;
        __builtin_memcpy(pair+len,pair,len);
        const row ordered[]={{pair,len,len},{pair+len,len,len}};
        const row reversed[]={ordered[1],ordered[0]};
        assert(Batch(cosines,ordered,q,2,w,tmp,0));
        assert(Batch(cosines,reversed,q,2,w,tmp,0));
        assert(cosines[0]==cosines[1] && cosines[0]>0.99f);
        assert(Batch(cosines,ordered,q,2,w,tmp,1));
        assert(cosines[0]==1 && cosines[1]==1);
        assert(Batch(cosines,reversed,q,2,w,tmp,1));
        assert(cosines[0]==1 && cosines[1]==1);
        const row single={pair,stride,stride};
        assert(Batch(cosines,&single,q,1,w,tmp,1));
        assert(cosines[0]==1);
        // Nonzero endpoint scales select the unrolled dense loop.
        q[128]=1;
        Encode(pair,q,5,w);
        assert(Batch(cosines,ordered,q,2,w,tmp,1/__builtin_sqrt(2.0)));
        assert(cosines[0]==1 && cosines[1]<0.71f);
        assert(Batch(cosines,rows,src,2,w,scratch,0.5));
        assert(Batch(cosines,rows,src,1,w,0,0.5));
        assert(cosines[0]==cosines[1] && cosines[0]>0.6);
        assert(Batch(cosines,rows,src,2,w,0,2));
        src[32]=1;
        src[48]=-1;
        assert(Batch(cosines,rows,src,2,w,scratch,2));
        src[32]=-1;
        src[48]=1;
        uint8_t q4[54],q8[102];
        Encode(q4,src,3,4);
        Encode(q8,src,3,8);
        double mixed[3];
        Reduce(mixed,q4,q8,3,4,8);
        assert(mixed[0]>1.8);
        Reduce(mixed,q4,q8,3,4,7);
        assert(mixed[0]>1.8 && mixed[1]>1.75 && mixed[2]>1.9);
#ifdef __ARM_FEATURE_DOTPROD
        ReduceProd(mixed,q4,q8,3,4,8);
        assert(mixed[0]>1.8);
        ReduceProd(mixed,q4,q8,3,4,7);
        assert(mixed[0]>1.8 && mixed[1]>1.75 && mixed[2]>1.9);
#endif
        for (int op=0;op<=6;op++) {
            double result[3]={0};
            Reduce(result,x,op<3?(const void *)src:x,3,w,op);
            if (op<3) assert((float)result[0]==scores[0]);
            if (op==2) assert(result[2]==2);
            if (op==3 || op==4) assert(result[0]>1.75);
            if (op==4 || op==5) assert(result[1]>1.75);
            if (op==6) assert(result[0]==0);
#ifdef __ARM_FEATURE_DOTPROD
            if (op>=3) {
                double other[3]={0};
                ReduceProd(other,x,x,3,w,op);
                for (int i=0;i<3;i++) assert(other[i]==result[i]);
            }
#endif
        }
        Normalize(dst,x,3,w,.5);
        Axpy(dst,x,3,w,-.5);
        assert(dst[32]==0);
        Scale(x,3,stride,2);
        assert(Extrema(dst,x,3,w));
        assert(dst[0]<-1.9f && dst[1]>1.7f);
        assert(isfinite(Sum(x,3,w)));

        // Exercise paired scoring and prepared rows with a zero first
        // scale, one nonzero block and a final negative-zero scale.
        float sparse[96]={0};
        sparse[32]=1;
        Encode(x,sparse,3,w);
        x[2*stride+1]=0x80;
        assert(Batch(cosines,rows,sparse,2,w,scratch,1));
        assert(cosines[0]==1 && cosines[1]==1);
        assert(Batch(cosines,rows,sparse,2,w,0,1));
        assert(cosines[0]==1 && cosines[1]==1);

        src[33]=INFINITY;
        Encode(x,src,3,w);
        assert(x[stride+1]==0x7e);
        x[1]=0x7c;
        assert(!Extrema(dst,x,3,w));
        assert(isnan(Sum(x,3,w)));
        assert(!Batch(scores,rows,src,2,w,scratch,0));
        assert(!Batch(scores,rows,src,2,w,0,0));
        assert(!Batch(scores,rows,src,1,w,0,0));
    }
}
