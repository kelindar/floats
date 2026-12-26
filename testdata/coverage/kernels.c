// Compile once for each gocc translation unit. Exercise the same
// block sizes as the Go dispatchers, with ordinary assertions enabled.
#include <assert.h>
#include <math.h>
#include <stddef.h>
#ifdef MX
#include "../../csrc/mx.c"
#else
#ifdef __aarch64__
#include "../../csrc/simd_arm64.c"
#else
#include "../../csrc/simd_amd64.c"
#endif
#endif

int main(void) {
    float x[64], dst[64];
    uint8_t q[128];
    for (int i=0;i<64;i++) x[i]=1;
#ifdef MX
    uint8_t s[2], t[2];
    packedEncodeSIMD(q,x,64);
    packedDecodeSIMD(dst,q,64);
    assert(dst[0]==1 && dst[63]==1);
    assert(packedDotSIMD(q,q,64)==64);
    assert(packedDotSIMD(q,q+16,32)==32);
    assert(packedDot32SIMD(q,x,64)==64);
    assert(packedDot32SIMD(q,x,56)==56);
    // Cross a signed 16-bit accumulator flush with a full-magnitude tail.
    uint8_t pos[1040], neg6[1040];
    __builtin_memset(pos,0x77,sizeof(pos));
    __builtin_memset(neg6,0xff,sizeof(neg6));
    assert(packedDotSIMD(pos,pos,2080)==2080*36);
    assert(packedDotSIMD(pos,neg6,2080)==-2080*36);
    assert(compactSumSIMD(q,NULL,5,4)==40);
    compactMinMaxSIMD(dst,q,NULL,1,4);
    assert(dst[0]==1 && dst[1]==1);
    compactMinMaxSIMD(dst,q,NULL,5,4);
    assert(dst[0]==1 && dst[1]==1);
    assert(compactDistanceSIMD(q,NULL,q,NULL,5,4)==0);
    uint8_t neg[16];
    for (int i=0;i<16;i++) neg[i]=i^8;
    packedScaleSIMD(q,neg,2);
    assert(packedDot32SIMD(q,x,64)==-64);
    normalizeWideSIMD(dst,64,0.5);
    assert(dst[0]==0.5f && dst[63]==0.5f);
    // E4M3 lane selection, including signed NaNs in the same vector.
    uint8_t raw[32]={0x7f,0xff,0x38,0xb8,1,0x80,0x7e,0xfe};
    s[0]=127;
    for (int i=0;i<8;i++) {
        mxDequantizeSIMD(dst,raw,s,1,8);
        assert(isnan(mxDotSIMD(raw,s,raw,s,1,8)));
        assert(isnan(mxDot32SIMD(raw,s,x,1,8)));
        assert(isnan(dst[i]) && isnan(dst[(i+1)%8]));
        assert(dst[(i+2)%8]==1 && dst[(i+3)%8]==-1);
        assert(dst[(i+4)%8]==0x1p-9f && signbit(dst[(i+5)%8]));
        assert(dst[(i+6)%8]==448 && dst[(i+7)%8]==-448);
        uint8_t last=raw[7];
        for (int j=7;j>0;j--) raw[j]=raw[j-1];
        raw[0]=last;
    }
    for (int w=4;w<=8;w+=4) {
        mxQuantizeSIMD(q,s,x,2,w);
        assert(s[0]==(w==4 ? 125 : 119));
        mxDequantizeSIMD(dst,q,s,2,w);
        assert(dst[0]==1 && dst[63]==1);
        t[0]=s[0]; t[1]=s[1];
        uint8_t other[64];
        __builtin_memcpy(other,q,w*8);
        assert(mxDotSIMD(q,s,other,t,2,w)==64);
        assert(mxDotSIMD(q,s,other,t,1,w)==32);
        // Independently invalidate each of the first pair's four scales.
        t[0]=255;
        assert(isnan(mxDotSIMD(q,s,other,t,2,w)));
        t[0]=s[0]; s[0]=255;
        assert(isnan(mxDotSIMD(q,s,other,t,2,w)));
        s[0]=t[0];
        assert(mxDotSIMD(q,s,q,t,2,w)==64);
        assert(mxDot32SIMD(q,s,x,2,w)==64);
        double sums[3];
        __auto_type cosine = w==4 ? mxCosine4SIMD : mxCosine8SIMD;
        cosine(sums,q,s,q,t,2);
        assert(sums[0]==64 && sums[1]==64 && sums[2]==64);
        float extrema[2];
        assert(compactSumSIMD(q,s,8,w)==64);
        assert(compactDistanceSIMD(q,s,q,s,8,w)==0);
        compactMinMaxSIMD(extrema,q,s,8,w);
        assert(extrema[0]==1 && extrema[1]==1);
        if (w==4) assert(compactSumSIMD(q,NULL,8,w)==256);

        mxScaleSIMD(q,s,2,-2,w);
        mxDequantizeSIMD(dst,q,s,2,w);
        assert(dst[0]==-2 && dst[63]==-2);
        mxQuantizeSIMD(q,s,x,2,w);
        // Three short-circuit vectors for the invalid-scale decision.
        t[1]=255;
        assert(isnan(mxDotSIMD(q,s,q,t,2,w)));
        assert(isnan(mxDotSIMD(q,s,other,t,2,w)));
        cosine(sums,q,s,q,t,2);
        assert(isnan(sums[0]));
        t[1]=s[1]; s[1]=255;
        assert(isnan(mxDotSIMD(q,s,q,t,2,w)));
        assert(isnan(mxDotSIMD(q,s,other,t,2,w)));
        cosine(sums,q,s,q,t,2);
        assert(isnan(sums[0]));
        assert(isnan(mxDot32SIMD(q,s,x,2,w)));
        for(int i=0;i<32;i++) x[i]=0;
        x[32]=INFINITY;
        mxQuantizeSIMD(q,s,x,2,w);
        assert(s[0]==0 && s[1]==255);
        mxDequantizeSIMD(dst,q,s,2,w);
        assert(dst[0]==0 && isnan(dst[32]));
        for(int i=0;i<64;i++) x[i]=1;
    }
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
        encode4(q,mix,8);
        assert(q[i]==2 && q[(i+1)%8]==1 && q[(i+2)%8]==7);
        assert(q[(i+3)%8]==0 && q[(i+4)%8]==0 && q[(i+5)%8]==7);
        encode8(q,mix,8);
        assert(q[i]==56 && q[(i+1)%8]==48 && q[(i+2)%8]==126);
        assert(q[(i+3)%8]==127 && q[(i+4)%8]==1 && q[(i+5)%8]==126);
    }
    uint16_t h[64];
    for (long n=8;n<=32;n+=8) {
        for (long w=4;w<=16;w*=2) {
            void *v=w==16 ? (void*)h : q;
            if(w==4){
                encode4(q,x,n); decode4(dst,q,n);
                assert(dot4(q,q,n)==n);
            } else if(w==8){
                encode8(q,x,n); decode8(dst,q,n);
                assert(dot8(q,q,n)==n);
            } else {
                encode16(h,x,n); decode16(dst,h,n);
                assert(dot16(h,h,n)==n);
            }
            assert(dst[0]==1 && dst[n-1]==1);
            assert(sumSIMD(v,n,w)==n);
            assert(squaresSIMD(v,n,w)==n);
            assert(dot32SIMD(v,x,n,w)==n);
            assert(distanceSIMD(v,v,n,w)==0);
            cosineSIMD(dst,v,v,n,w);
            assert(dst[0]==n && dst[1]==n && dst[2]==n);
            minmaxSIMD(dst,v,n,w);
            assert(dst[0]==1 && dst[1]==1);
            scaleSIMD(v,v,n,2,w);
            normalizeSIMD(dst,v,n,0.5f,w);
            assert(dst[0]==1 && dst[n-1]==1);
        }
    }
#endif
    return 0;
}
