#include "mixed.h"

// Reuse the same expansion as MX Dot32. E2M1 lanes hold half-units,
// E4M3 lanes hold values divided by 256, binary16 lanes are unscaled.
// Float64 products cover even the largest finite MX value and query.
// Reduce horizontally once per row instead of once per block.
INLINE void searchLoop(double *out,const uint8_t *x,const uint8_t *sx,
                       const float *y,long blocks,int w,int cosine) {
    bytes32 peak=0;
    wide8 xy=0,xx=0,yy=0;
    for (long i=0;i<blocks;i++,x+=4*w,y+=32) {
        wide8 v[4];
        if (w==16) {
            for (int j=0;j<4;j++) {
                half8 h;
                __builtin_memcpy(&h,x+16*j,16);
                v[j]=__builtin_convertvector(h,wide8);
            }
        } else {
            mixedInput(x,&peak,w,&v[0],&v[1],&v[2],&v[3]);
        }
        wide8 first=__builtin_convertvector(read8(y),wide8);
        wide8 dot=v[0]*first,squares=v[0]*v[0],query=first*first;
        #pragma clang loop unroll(full)
        for (int j=1;j<4;j++) {
            wide8 q=__builtin_convertvector(read8(y+8*j),wide8);
            dot+=v[j]*q;
            squares+=v[j]*v[j];
            if (cosine) query+=q*q;
        }
        if (w!=16 && sx) {
            if (__builtin_expect(sx[i]==255,0)) {
                out[0]=out[1]=out[2]=asFloat(0x7fc00000);
                return;
            }
            double scale=power(sx[i]-127);
            xy+=dot*scale;
            xx+=squares*(scale*scale);
        } else {
            xy+=dot;
            xx+=squares;
        }
        if (cosine) yy+=query;
    }
    double unit=w==4 ? 0.5 : (w==8 ? 256 : 1);
    if (__builtin_reduce_max(peak)==127) unit=asFloat(0x7fc00000);
    out[0]=totalWide(&xy)*unit;
    out[1]=totalWide(&xx)*(unit*unit);
    out[2]=totalWide(&yy);
}

INLINE void search(double *out,const uint8_t *x,const uint8_t *sx,
                   const float *y,long blocks,long w,int cosine) {
    if (w==4) searchLoop(out,x,sx,y,blocks,4,cosine);
    else if (w==8) searchLoop(out,x,sx,y,blocks,8,cosine);
    else searchLoop(out,x,sx,y,blocks,16,cosine);
}
