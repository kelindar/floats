#include <assert.h>
#ifdef LMSEARCH_WIDE
#include "../../csrc/lmsearch_wide_amd64.c"
#define decode lmDecodeWide
#define score4 lmSearch4Wide
#define score8 lmSearch8Wide
#else
#include "../../csrc/lmsearch.c"
#define decode lmDecodeSIMD
#define score4 lmSearch4SIMD
#define score8 lmSearch8SIMD
#endif

int main(void) {
    uint8_t x[256],y[256];
    float book[256],dst[256],q[256];
    for (int i=0;i<256;i++) {
        x[i]=i;
        y[i]=255-i;
        q[i]=i-63;
    }
    for (int w=4;w<=8;w+=4) {
        for (int i=0;i<(1<<w);i++) book[i]=i-((1<<w)-1)*0.5f;
        decode(dst,x,book,256,2,w);
        if (w==4) {
            double got[3],want=0;
            score4(got,x,(const uint8_t *)q,book,LM_LANES,0);
            for (int i=0;i<LM_LANES;i++) want+=dst[i]*q[i]*0.5;
            assert(got[0]==want);
        }
        for (int op=0;op<=6;op++) {
            const uint8_t *other=op<3 ? (const uint8_t *)q : y;
            double got[3]={0,2,-3},xy=0,xx=0,yy=0;
            if (w==4) score4(got,x,other,book,256,op);
            else score8(got,x,other,book,256,op);
            for (int i=0;i<256;i++) {
                int ix=w==4 ? x[i/2]>>(4*(i%2))&15 : x[i];
                double a=book[ix],b=op<3 ? q[i] : -a;
                assert(dst[i]==a*2);
                if (op==6) xy+=(a*2+b*3)*(a*2+b*3);
                else if (op!=5) xy+=a*b;
                if (op==1 || op==2 || op==4 || op==5) xx+=a*a;
                if (op==2 || op==4) yy+=b*b;
            }
            assert(got[0]==xy && got[1]==xx && got[2]==yy);
        }
    }
}
