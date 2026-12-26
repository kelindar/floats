#include "lm_reduce.h"

// One 128-byte plane contains one byte of each negative centroid.
// VPERMI2B selects from two registers using the low seven index bits.
INLINE __m512i plane(const uint8_t *p,__m512i ix) {
    return _mm512_permutex2var_epi8(_mm512_loadu_si512(p),ix,_mm512_loadu_si512(p+64));
}

INLINE void mixed8(double *out,const uint8_t *x,const float *q,const uint8_t *table,long n,int op) {
    lmValues dot=0;
    lmSums xy=0,xx=0,yy=0;
    for (long i=0;i<n;i+=64) {
        // Transpose groups of four indices before the lane-local unpacks.
        // This restores contiguous query order without changing reductions.
        __m512i order=_mm512_setr_epi32(0,4,8,12,1,5,9,13,2,6,10,14,3,7,11,15);
        __m512i raw=_mm512_permutexvar_epi32(order,_mm512_loadu_si512(x+i));
        __m512i ix=_mm512_min_epu8(raw,~raw);
        __m512i a=plane(table,ix), b=plane(table+128,ix);
        __m512i c=plane(table+256,ix), d=plane(table+384,ix)^(raw&_mm512_set1_epi8(-128));
        __m512i lo=_mm512_unpacklo_epi8(a,b), hi=_mm512_unpacklo_epi8(c,d);
        __m512i lo2=_mm512_unpackhi_epi8(a,b), hi2=_mm512_unpackhi_epi8(c,d);
        __m512i v[4]={_mm512_unpacklo_epi16(lo,hi),_mm512_unpackhi_epi16(lo,hi),
                      _mm512_unpacklo_epi16(lo2,hi2),_mm512_unpackhi_epi16(lo2,hi2)};
        #pragma clang loop unroll(full)
        for (int j=0;j<4;j++) {
            lmValues r=_mm512_castsi512_ps(v[j]),s=_mm512_loadu_ps(q+i+16*j);
            if (op==0) dot+=r*s;
            else {
                lmSums u=__builtin_convertvector(r,lmSums), w=__builtin_convertvector(s,lmSums);
                xy+=u*w;
                xx+=u*u;
                if (op==2) yy+=w*w;
            }
        }
    }
    if (op==0) xy=__builtin_convertvector(dot,lmSums);
    out[0]=lmTotal(&xy);
    out[1]=lmTotal(&xx);
    out[2]=lmTotal(&yy);
}

// gocc: lmMixed8VBMI(out unsafe.Pointer, x unsafe.Pointer, q unsafe.Pointer, table unsafe.Pointer, n int, op int)
void lmMixed8VBMI(double *out,const uint8_t *x,const float *q,const uint8_t *table,long n,long op) {
    if (op==0) mixed8(out,x,q,table,n,0);
    else if (op==1) mixed8(out,x,q,table,n,1);
    else mixed8(out,x,q,table,n,2);
}
