#include <assert.h>
#include <math.h>
#ifdef __aarch64__
#include "../../csrc/dot_arm64.c"
#else
#include "../../csrc/dot_amd64.c"
#endif

int main(void) {
    // Exercise both sides of the horizontal reduction bound and all tails.
    static uint8_t x[(1<<22)+64], y[sizeof x];
    __builtin_memset(x,0x77,sizeof x);
    __builtin_memset(y,0xff,sizeof y);
    assert(packedDotProd(x,y,(1<<23)+128)==-36.0*((1<<23)+128));
    assert(packedDotProd(x,x,224)==36*224);
    assert(packedDotProd(x,y,32)==-36*32);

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
    float q[32];
    for (int i=0;i<32;i++) q[i]=1;
    assert(packedDot32Wide(x,q,8)==48);
    assert(packedDot32Wide(x,q,24)==144);
    assert(packedDot32Wide(x,q,16)==96);
    assert(packedDot32Wide(x,q,32)==192);
    assert(mxDot32Wide(x,sx,q,1,4)==192);
    assert(mxDot32Wide(x,sx,q,1,8)==7680);
    x[31]=0xff;
    assert(isnan(mxDot32Wide(x,sx,q,1,8)));
    sx[0]=255;
    assert(isnan(mxDot32Wide(x,sx,q,1,4)));
    assert(isnan(mxDot32Wide(x,sx,q,1,8)));
#endif
    return 0;
}
