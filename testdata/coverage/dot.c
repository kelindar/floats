// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

#include <assert.h>
#include <math.h>
#ifdef __aarch64__
#include "../../internal/fpsimd/csrc/dot_arm64.c"
#else
#include "../../internal/fpsimd/csrc/dot_amd64.c"
#include "search.h"
#endif

int main(void) {
#ifdef __AVX512F__
    float v[8]={1,2};
    double r[3];
    for (int op=0;op<6;op++) {
        Reduce32Wide(r,v,v,8,op);
        assert(r[0]==(op==3 ? 0 : op==4 ? 3 : 5));
    }
#endif
    // Exercise both sides of the horizontal reduction bound and all tails.
    static uint8_t x[(1<<22)+64], y[sizeof x];
    __builtin_memset(x,0x77,sizeof x);
    __builtin_memset(y,0xff,sizeof y);
    assert(PackedDotProd(x,y,(1<<23)+128)==-36.0*((1<<23)+128));
    assert(PackedDotProd(x,x,224)==36*224);
    assert(PackedDotProd(x,y,32)==-36*32);
#ifdef __aarch64__
    double sums[3];
    PackedCosineProd(sums,x,y,128);
    assert(sums[0]==-128*36 && sums[1]==128*36 && sums[2]==128*36);
#endif

#ifndef __aarch64__
    checkSearch();
    uint16_t halves[64];
    float src[64]={1},result[3];
    src[32]=-1;
    uint8_t codes[64];
    Encode8Wide(codes,src,64);
    assert(codes[0]==0x38 && codes[32]==0xb8);
    Encode4Wide(codes,src,64);
    assert(codes[0]==2 && codes[16]==10);
    halves[33]=42;
    Encode16Wide(halves,src,33);
    assert(halves[32]==0xbc00 && halves[33]==42);
    Encode16Wide(halves,src,64);
    const uint8_t *h=(const uint8_t*)halves;
    const halfRow views[]={{h,32,32},{h+64,32,32},{h,32,32}};
    assert(CosineBatch16(result,views,src,3,2));
    assert(result[0]==1 && result[1]==-1);
    assert(CosineBatch16(result,views,src,1,0.5) && result[0]==0.5);
    const halfRow partial={h,33,33};
    assert(CosineBatch16(result,&partial,src,1,1/__builtin_sqrt(2.0)));
    assert(result[0]==1);
    src[0]=0x1p31f;
    assert(!CosineBatch16(result,views,src,1,1));
    double norm[3];
    Cosine32Wide(norm,h,src,1,16);
    assert(norm[0]==0x1p31);
    src[0]=0x1p-31f;
    Cosine32Wide(norm,h,src,1,16);
    assert(norm[0]==0x1p-31);
    // Exercise both full groups and the eight-element remainder.
    uint8_t a8[64],b8[64];
    uint16_t a16[64],b16[64];
    float query[64];
    for (int i=0;i<64;i++) {
        a8[i]=0x38; b8[i]=0xc0;
        a16[i]=0x3c00; b16[i]=0xc000;
        query[i]=-2;
    }
    for (int n=8;n<=64;n+=8) {
        assert(FlatDotWide(a8,b8,n,8,0)==-2*n);
        assert(FlatDotWide(a8,(const uint8_t*)query,n,8,1)==-2*n);
        assert(FlatDotWide((const uint8_t*)a16,(const uint8_t*)b16,n,16,0)==-2*n);
        assert(FlatDotWide((const uint8_t*)a16,(const uint8_t*)query,n,16,1)==-2*n);
    }
    const uint8_t *flat[4]={a8,b8,(const uint8_t*)a16,(const uint8_t*)b16};
    const uint8_t *flat16[4]={flat[2],flat[3],flat[2],flat[3]};
    float batch[4];
    FlatBatchWide(batch,flat16,query,64,16);
    assert(batch[0]==-128 && batch[1]==256);
    b8[63]=0xff;
    FlatBatchWide(batch,flat,query,64,8);
    assert(batch[0]==-128 && isnan(batch[1]));
    assert(isnan(FlatDotWide(a8,b8,64,8,0)));
    a8[7]=0x7f;
    assert(isnan(FlatDotWide(a8,(const uint8_t*)query,8,8,1)));

    double sums[3];
    PackedCosineWide(sums,x,y,128);
    assert(sums[0]==-128*36 && sums[1]==128*36 && sums[2]==128*36);
    const uint8_t *rows[4]={x,y,x,y};
    float scores[4],q[32];
    for (int i=0;i<32;i++) q[i]=1;
    PackedBatchWide(scores,rows,q,32);
    assert(scores[0]==192 && scores[1]==-192 && scores[2]==192 && scores[3]==-192);
    assert(PackedDot32Wide(x,q,8)==48);
    assert(PackedDot32Wide(x,q,24)==144);
    assert(PackedDot32Wide(x,q,16)==96);
    assert(PackedDot32Wide(x,q,32)==192);
#endif
    return 0;
}
