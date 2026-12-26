#include "lm_reduce.h"

// One 128-byte plane contains one byte of each negative centroid.
// VPERMI2B selects from two registers using the low seven index bits.
INLINE __m512i plane(const uint8_t *p,__m512i ix) {
    return _mm512_permutex2var_epi8(_mm512_loadu_si512(p),ix,_mm512_loadu_si512(p+64));
}

INLINE void read64(const uint8_t *x,const uint8_t *table,lmValues *v) {
    // Transpose groups of four indices before the lane-local unpacks.
    // This restores contiguous query order without changing reductions.
    __m512i order=_mm512_setr_epi32(0,4,8,12,1,5,9,13,2,6,10,14,3,7,11,15);
    __m512i raw=_mm512_permutexvar_epi32(order,_mm512_loadu_si512(x));
    __m512i ix=_mm512_min_epu8(raw,~raw);
    __m512i a=plane(table,ix), b=plane(table+128,ix);
    __m512i c=plane(table+256,ix), d=plane(table+384,ix)^(raw&_mm512_set1_epi8(-128));
    __m512i lo=_mm512_unpacklo_epi8(a,b), hi=_mm512_unpacklo_epi8(c,d);
    __m512i lo2=_mm512_unpackhi_epi8(a,b), hi2=_mm512_unpackhi_epi8(c,d);
    v[0]=_mm512_castsi512_ps(_mm512_unpacklo_epi16(lo,hi));
    v[1]=_mm512_castsi512_ps(_mm512_unpackhi_epi16(lo,hi));
    v[2]=_mm512_castsi512_ps(_mm512_unpacklo_epi16(lo2,hi2));
    v[3]=_mm512_castsi512_ps(_mm512_unpackhi_epi16(lo2,hi2));
}

// gocc: lmDecode8VBMI(dst unsafe.Pointer, x unsafe.Pointer, table unsafe.Pointer, n int, scale float32)
void lmDecode8VBMI(float *dst,const uint8_t *x,const uint8_t *table,long n,float scale) {
    for (long i=0;i<n;i+=64) {
        lmValues v[4];
        read64(x+i,table,v);
        #pragma clang loop unroll(full)
        for (int j=0;j<4;j++) _mm512_storeu_ps(dst+i+16*j,v[j]*scale);
    }
}

// Keep the 16-lane accumulation order of lmLoop. The second operand
// is a float32 query for ops 0..2 and another packed row for 3, 4 and 6.
// Norm (5) reads only x. Each call below specializes op at compile time.
INLINE void search8(double *out,const uint8_t *x,const void *y,const uint8_t *table,long n,int op) {
    lmValues dot=0;
    lmSums xy=0,xx=0,yy=0;
    for (long i=0;i<n;i+=64) {
        lmValues v[4],other[4];
        read64(x+i,table,v);
        if (op>=3 && op!=5) read64((const uint8_t*)y+i,table,other);
        #pragma clang loop unroll(full)
        for (int j=0;j<4;j++) {
            lmValues r=v[j],s;
            if (op<3) s=_mm512_loadu_ps((const float*)y+i+16*j);
            else if (op!=5) s=other[j];
            if (op==0 || op==3) dot+=r*s;
            else if (op==6) {
                lmSums d=__builtin_convertvector(r*(float)out[1],lmSums)-__builtin_convertvector(s*(float)out[2],lmSums);
                xy+=d*d;
            } else {
                lmSums u=__builtin_convertvector(r,lmSums);
                xx+=u*u;
                if (op!=5) {
                    lmSums w=__builtin_convertvector(s,lmSums);
                    xy+=u*w;
                    if (op!=1) yy+=w*w;
                }
            }
        }
    }
    if (op==0 || op==3) xy=__builtin_convertvector(dot,lmSums);
    out[0]=lmTotal(&xy);
    out[1]=lmTotal(&xx);
    out[2]=lmTotal(&yy);
}

// gocc: lmSearch8VBMI(out unsafe.Pointer, x unsafe.Pointer, y unsafe.Pointer, table unsafe.Pointer, n int, op int)
void lmSearch8VBMI(double *out,const uint8_t *x,const void *y,const uint8_t *table,long n,long op) {
    if (op==0) search8(out,x,y,table,n,0);
    else if (op==1) search8(out,x,y,table,n,1);
    else if (op==2) search8(out,x,y,table,n,2);
    else if (op==3) search8(out,x,y,table,n,3);
    else if (op==4) search8(out,x,y,table,n,4);
    else if (op==5) search8(out,x,y,table,n,5);
    else search8(out,x,y,table,n,6);
}

// Scaling the table once also preserves the rounding of individual products.
// Each output lane uses the low four bits selected from a broadcast word.
// gocc: lmDecode4VBMI(dst unsafe.Pointer, x unsafe.Pointer, book unsafe.Pointer, n int, scale float32)
void lmDecode4VBMI(float *dst,const uint8_t *x,const float *book,long n,float scale) {
    __m512 values=_mm512_loadu_ps(book)*scale;
    __m512i offsets=_mm512_setr_epi32(0,4,8,12,16,20,24,28,32,36,40,44,48,52,56,60);
    for (long i=0;i<n;i+=16) {
        uint64_t word;
        __builtin_memcpy(&word,x+i/2,8);
        __m512i ix=_mm512_multishift_epi64_epi8(offsets,_mm512_set1_epi64(word));
        _mm512_storeu_ps(dst+i,_mm512_permutexvar_ps(ix,values));
    }
}
