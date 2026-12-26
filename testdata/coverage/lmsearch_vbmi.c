#include <assert.h>
#include "../../csrc/lmsearch_vbmi_amd64.c"

int main(void) {
    uint8_t x[256],y[256],table[512];
    float q[256],book[16],dst[256];
    for (int i=0;i<256;i++) {
        x[i]=i;
        y[i]=255-i;
        q[i]=i-63;
        if (i<16) book[i]=i-7.5f;
        if (i<128) {
            float v=i-127.5f;
            for (int j=0;j<4;j++) table[j*128+i]=((uint8_t*)&v)[j];
        }
    }
    lmDecode4VBMI(dst,x,book,256,-2);
    for (int i=0;i<256;i++) assert(dst[i]==-2*book[x[i/2]>>(i%2*4)&15]);
    lmDecode8VBMI(dst,x,table,256,2);
    for (int op=0;op<=6;op++) {
        double out[3]={0,2,-3},xy=0,xx=0,yy=0;
        lmSearch8VBMI(out,x,op<3 ? (const void*)q : y,table,256,op);
        for (int i=0;i<256;i++) {
            double a=i-127.5,b=op<3 ? q[i] : -a;
            assert(dst[i]==2*a);
            if (op==6) xy+=(2*a+3*b)*(2*a+3*b);
            else if (op!=5) xy+=a*b;
            if (op==1 || op==2 || op==4 || op==5) xx+=a*a;
            if (op==2 || op==4) yy+=b*b;
        }
        assert(out[0]==xy && out[1]==xx && out[2]==yy);
    }
}
