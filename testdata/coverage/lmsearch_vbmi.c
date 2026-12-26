#include <assert.h>
#include "../../csrc/lmsearch_vbmi_amd64.c"

int main(void) {
    uint8_t x[256], table[512];
    float q[256];
    for (int i=0;i<256;i++) {
        x[i]=i;
        q[i]=i-63;
        if (i<128) {
            float v=i-127.5f;
            for (int j=0;j<4;j++) table[j*128+i]=((uint8_t*)&v)[j];
        }
    }
    for (int op=0;op<=2;op++) {
        double out[3],xy=0,xx=0,yy=0;
        lmMixed8VBMI(out,x,q,table,256,op);
        for (int i=0;i<256;i++) {
            double a=i-127.5;
            xy+=a*q[i];
            if (op) xx+=a*a;
            if (op==2) yy+=q[i]*q[i];
        }
        assert(out[0]==xy && out[1]==xx && out[2]==yy);
    }
}
