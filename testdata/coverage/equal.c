#include <assert.h>
#include "../../csrc/equal.c"

int main(void) {
    uint8_t x[64]={0}, y[64]={0}, sx[2]={127,127},sy[2]={127,127};
    for (int w=4;w<=16;w*=2) {
        assert(equalSIMD(x,y,64,w));
        y[63]=0x80;
        assert(equalSIMD(x,y,64,w));
        y[63]=1;
        assert(!equalSIMD(x,y,64,w));
        y[63]=0;
    }
    for (int w=4;w<=8;w*=2) {
        assert(mxEqualSIMD(x,sx,y,sy,2,w));
        sx[1]=128;
        x[w*4]=w==4 ? 2 : 0x38;
        y[w*4]=w==4 ? 4 : 0x40;
        assert(mxEqualSIMD(x,sx,y,sy,2,w));
        sx[1]=sy[1]=254;
        assert(!mxEqualSIMD(x,sx,y,sy,2,w));
        sx[1]=sy[1]=255;
        assert(!mxEqualSIMD(x,sx,y,sy,2,w));
        x[w*4]=y[w*4]=0;
        sx[1]=sy[1]=127;
    }
    return 0;
}
