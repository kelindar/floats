// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

// Compile once for each gocc translation unit. Exercise the same
// block sizes as the Go dispatchers, with ordinary assertions enabled.
#include <assert.h>
#include <math.h>
#include <stddef.h>
#ifdef PACKED
#include "../../internal/fpsimd/csrc/packed.c"
#include "search.h"
#else
#ifdef __aarch64__
#include "../../internal/fpsimd/csrc/simd_arm64.c"
#else
#include "../../internal/fpsimd/csrc/simd_amd64.c"
#endif
#endif

int main(void) {
    float x[64], dst[64];
    uint8_t q[128];
    for (int i=0;i<64;i++) x[i]=1;
#ifdef PACKED
    checkSearch();
    PackedEncode(q,x,56);
    PackedDecode(dst,q,56);
    assert(dst[55]==1);
    PackedEncode(q,x,64);
    PackedDecode(dst,q,64);
    assert(dst[0]==1 && dst[63]==1);
    assert(PackedDot(q,q,64)==64);
    assert(PackedDot(q,q+16,32)==32);
    assert(PackedDot32(q,x,64)==64);
    assert(PackedDot32(q,x,56)==56);
    const uint8_t *rows[4]={q,q,q,q};
    float scores[4];
    PackedBatch(scores,rows,x,64);
    for(int j=0;j<4;j++) assert(scores[j]==64);
    Axpy(dst,q,56,4,-2);
    assert(dst[0]==-1 && dst[55]==-1 && dst[56]==1);
    uint8_t eight[64];
    __builtin_memset(eight,0x38,64);
    Axpy(dst,eight,56,8,2);
    assert(dst[55]==1);
    _Float16 halves[64];
    for(int i=0;i<64;i++) halves[i]=1;
    Axpy(dst,(const uint8_t*)halves,64,16,2);
    assert(dst[63]==3);
    uint8_t tmp[128];
    Convert(tmp,(const uint8_t*)halves,2,(8<<8)|16);
    assert(tmp[63]==0x38);
    Convert(tmp,q,2,(8<<8)|4);
    assert(tmp[63]==0x38);
    Convert(tmp,eight,2,(4<<8)|8);
    assert(tmp[31]==0x22);
    Convert(tmp,q,2,(16<<8)|4);
    assert(tmp[127]==0x3c);
    Convert(tmp,(const uint8_t*)halves,2,(4<<8)|16);
    assert(tmp[0]==0x22 && tmp[31]==0x22);
    PackedDecode(dst,q,64);
    // Cross a signed 16-bit accumulator flush with a full-magnitude tail.
    uint8_t pos[1040], neg6[1040];
    __builtin_memset(pos,0x77,sizeof(pos));
    __builtin_memset(neg6,0xff,sizeof(neg6));
    assert(PackedDot(pos,pos,2080)==2080*36);
    assert(PackedDot(pos,neg6,2080)==-2080*36);
    double cos4[3];
    PackedCosine(cos4,pos,neg6,2080);
    assert(cos4[0]==-2080*36 && cos4[1]==2080*36 && cos4[2]==2080*36);
    assert(CompactSum(q,5)==40);
    CompactMinMax(dst,q,1);
    assert(dst[0]==1 && dst[1]==1);
    CompactMinMax(dst,q,5);
    assert(dst[0]==1 && dst[1]==1);
    assert(CompactDistance(q,q,5)==0);
    // Cross the packed distance accumulator flush, then take both tails.
    static uint8_t plus[131124],minus[131124];
    __builtin_memset(plus,0x77,sizeof(plus));
    __builtin_memset(minus,0xff,sizeof(minus));
    assert(CompactDistance(plus,minus,32781)==32781*8*144);
    uint8_t neg[16];
    for (int i=0;i<16;i++) neg[i]=i^8;
    PackedScale(q,neg,2);
    assert(PackedDot32(q,x,64)==-64);
    CompactNormalize(dst,q,8,0.5);
    assert(dst[0]==-0.5f && dst[63]==-0.5f);
#else
    // Check both outcomes of all narrow.h lane masks at every position.
    for (int i=0;i<8;i++) {
        float mix[8]={0};
        mix[i]=1;
        mix[(i+1)%8]=0.5f;
        mix[(i+2)%8]=INFINITY;
        mix[(i+3)%8]=NAN;
        mix[(i+4)%8]=0x1p-9f;
        mix[(i+5)%8]=4096;
        Encode8(q,mix,8);
        assert(q[i]==56 && q[(i+1)%8]==48 && q[(i+2)%8]==126);
        assert(q[(i+3)%8]==127 && q[(i+4)%8]==1 && q[(i+5)%8]==126);
    }
    uint16_t h[64];
#ifdef __AVX2__
    Encode16(h,x,15);
    Decode16(dst,h,15);
    assert(dst[14]==1);
#endif
    for (long n=8;n<=32;n+=8) {
        for (long w=8;w<=16;w*=2) {
            void *v=w==16 ? (void*)h : q;
            if(w==8){
                Encode8(q,x,n); Decode8(dst,q,n);
                assert(Dot8(q,q,n)==n);
            } else {
                Encode16(h,x,n); Decode16(dst,h,n);
                assert(Dot16(h,h,n)==n);
            }
            assert(dst[0]==1 && dst[n-1]==1);
            assert(Sum(v,n,w)==n);
            assert(Squares(v,n,w)==n);
            if (n==32) {
                const uint8_t *rows[4]={v,v,v,v};
                float scores[4];
                FlatBatch(scores,rows,x,n,w);
                assert(scores[3]==n);
            }
            assert(Dot32(v,x,n,w)==n);
            assert(Distance(v,v,n,w)==0);
            Cosine(dst,v,v,n,w);
            assert(dst[0]==n && dst[1]==n && dst[2]==n);
            MinMax(dst,v,n,w);
            assert(dst[0]==1 && dst[1]==1);
            Scale(v,n,2,w);
            assert(Sum(v,n,w)==2*n);
            Normalize(dst,v,n,0.5f,w);
            assert(dst[0]==1 && dst[n-1]==1);
        }
    }
#endif
    return 0;
}
