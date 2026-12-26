#include <assert.h>
#include <math.h>
#ifdef __aarch64__
#include "../../csrc/dot_arm64.c"
#else
#include "../../csrc/dot_amd64.c"
#include "search.h"
#endif

int main(void) {
    // Exercise both sides of the horizontal reduction bound and all tails.
    static uint8_t x[(1<<22)+64], y[sizeof x];
    __builtin_memset(x,0x77,sizeof x);
    __builtin_memset(y,0xff,sizeof y);
    assert(packedDotProd(x,y,(1<<23)+128)==-36.0*((1<<23)+128));
    assert(packedDotProd(x,x,224)==36*224);
    assert(packedDotProd(x,y,32)==-36*32);
#ifdef __aarch64__
    double sums[3];
    packedCosineProd(sums,x,y,128);
    assert(sums[0]==-128*36 && sums[1]==128*36 && sums[2]==128*36);
#endif

    uint8_t sx[7]={127,128,129,130,131,132,133};
    uint8_t sy[7]={127,126,125,124,123,122,121};
    assert(mxDotProd(x,sx,y,sy,7)==-36*224);
    for (int i=0;i<7;i++) {
        sx[i]=255;
        assert(isnan(mxDotProd(x,sx,y,sy,7)));
        sx[i]=127+i;
        sy[i]=255;
        assert(isnan(mxDotProd(x,sx,y,sy,7)));
        sy[i]=127-i;
    }
#ifndef __aarch64__
    checkSearch();
    for (int w=4;w<=8;w+=4) {
        float src[128]={0}, dst[128];
        uint8_t data[128], scales[4];
        src[32]=1; src[64]=__FLT_MAX__; src[96]=INFINITY;
        mxQuantizeWide(data,scales,src,4,w);
        assert(scales[0]==0 && scales[1]==(w==4?125:119));
        assert(scales[2]==(w==4?252:246) && scales[3]==255);
        mxDecodeWide(dst,data,scales,4,w);
        assert(dst[32]==1 && isfinite(dst[64]) && isnan(dst[96]));
        assert(mxDistanceWide(data,scales,data,scales,3,w)==0);
        scales[1]=1; scales[2]=247;
        mxDecodeWide(dst,data,scales,4,w);
        assert(isnan(mxDistanceWide(data,scales,data,scales,4,w)));
    }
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
        assert(flatDotWide(a8,b8,n,8,0)==-2*n);
        assert(flatDotWide(a8,(const uint8_t*)query,n,8,1)==-2*n);
        assert(flatDotWide((const uint8_t*)a16,(const uint8_t*)b16,n,16,0)==-2*n);
        assert(flatDotWide((const uint8_t*)a16,(const uint8_t*)query,n,16,1)==-2*n);
    }
    const uint8_t *flat[4]={a8,b8,(const uint8_t*)a16,(const uint8_t*)b16};
    const uint8_t *flat16[4]={flat[2],flat[3],flat[2],flat[3]};
    float batch[4];
    flatBatchWide(batch,flat16,query,64,16);
    assert(batch[0]==-128 && batch[1]==256);
    b8[63]=0xff;
    flatBatchWide(batch,flat,query,64,8);
    assert(batch[0]==-128 && isnan(batch[1]));
    assert(isnan(flatDotWide(a8,b8,64,8,0)));
    a8[7]=0x7f;
    assert(isnan(flatDotWide(a8,(const uint8_t*)query,8,8,1)));

    double sums[3];
    packedCosineWide(sums,x,y,128);
    assert(sums[0]==-128*36 && sums[1]==128*36 && sums[2]==128*36);
    const uint8_t *rows[4]={x,y,x,y};
    float scores[4],q[32];
    for (int i=0;i<32;i++) q[i]=1;
    packedBatchWide(scores,rows,q,32);
    assert(scores[0]==192 && scores[1]==-192 && scores[2]==192 && scores[3]==-192);
    assert(packedDot32Wide(x,q,8)==48);
    assert(packedDot32Wide(x,q,24)==144);
    assert(packedDot32Wide(x,q,16)==96);
    assert(packedDot32Wide(x,q,32)==192);
    assert(mxDot32Wide(x,sx,q,1,4)==192);
    assert(mxDot32Wide(x,sx,q,1,8)==7680);
    const uint8_t *factors[4]={sx,sx,sx,sx};
    mxBatchWide(scores,rows,factors,q,1,4);
    assert(scores[0]==192);
    mxBatchWide(scores,rows,factors,q,1,8);
    assert(scores[0]==7680);
    x[31]=0xff;
    mxBatchWide(scores,rows,factors,q,1,8);
    assert(isnan(scores[0]));
    assert(isnan(mxDot32Wide(x,sx,q,1,8)));
    sx[0]=255;
    assert(isnan(mxDot32Wide(x,sx,q,1,4)));
    assert(isnan(mxDot32Wide(x,sx,q,1,8)));
#endif
    return 0;
}
