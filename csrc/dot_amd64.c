#include "mixed.h"

// VPDPBUSD multiplies unsigned magnitudes by signed half-units. Fold
// both signs into the right operand before splitting the nibbles.
INLINE __m512i dotBytes(__m512i a,__m512i b,__m512i acc) {
    __m512i u=_mm512_shuffle_epi8(_mm512_broadcast_i32x4((__m128i)magnitudes),a);
    __m512i v=_mm512_shuffle_epi8(_mm512_broadcast_i32x4((__m128i)signedUnits),b);
    return _mm512_dpbusd_epi32(acc,u,v);
}

INLINE __m512i dot128Units(const uint8_t *x,const uint8_t *y,__m512i acc) {
    __m512i a=_mm512_loadu_si512(x), b=_mm512_loadu_si512(y);
    b ^= a & _mm512_set1_epi8((char)0x88);
    __m512i mask=_mm512_set1_epi8(15);
    acc=dotBytes(a&mask,b&mask,acc);
    return dotBytes(_mm512_srli_epi16(a,4)&mask,_mm512_srli_epi16(b,4)&mask,acc);
}

// gocc: packedDotProd(x unsafe.Pointer, y unsafe.Pointer, n int) float64
double packedDotProd(const uint8_t *x,const uint8_t *y,long n) {
    int64_t sum=0;
    // Keep even the horizontal sum below INT32_MAX (2^23 * 144).
    long i=0;
    while (i+128<=n) {
        long end=i+(1<<23)<n ? i+(1<<23) : n;
        __m512i acc=_mm512_setzero_si512();
        for (;i+128<=end;i+=128) acc=dot128Units(x+i/2,y+i/2,acc);
        sum+=_mm512_reduce_add_epi32(acc);
    }
    for (;i<n;i+=32) sum+=block4(x+i/2,y+i/2);
    return sum*0.25;
}

typedef uint8_t codes4 __attribute__((ext_vector_type(4)));
typedef int32_t ints4 __attribute__((ext_vector_type(4)));
typedef int64_t longs4 __attribute__((ext_vector_type(4)));
typedef double doubles4 __attribute__((ext_vector_type(4)));

// gocc: mxDotProd(x unsafe.Pointer, sx unsafe.Pointer, y unsafe.Pointer, sy unsafe.Pointer, blocks int) float64
double mxDotProd(const uint8_t *x,const uint8_t *sx,const uint8_t *y,const uint8_t *sy,long blocks) {
    double sum=0;
    long b=0;
    for (;b+4<=blocks;b+=4) {
        codes4 a,c;
        __builtin_memcpy(&a,sx+b,4);
        __builtin_memcpy(&c,sy+b,4);
        ints4 u=__builtin_convertvector(a,ints4), v=__builtin_convertvector(c,ints4);
        if (__builtin_reduce_or(__builtin_elementwise_max(u,v)==255)) return asFloat(0x7fc00000);
        // Each group of four int32 lanes belongs to a separate MX block.
        __m512i r=dot128Units(x+b*16,y+b*16,_mm512_setzero_si512());
        r=_mm512_add_epi32(r,_mm512_shuffle_epi32(r,0x4e));
        r=_mm512_add_epi32(r,_mm512_shuffle_epi32(r,0xb1));
        ints4 partial=__builtin_shufflevector((__v16si)r,(__v16si)r,0,4,8,12);
        doubles4 scales=(doubles4)(__builtin_convertvector(u+v+(1023-256),longs4)<<52);
        doubles4 values=__builtin_convertvector(partial,doubles4)*scales;
        // Preserve scalar block order, including the transition into the tail.
        for (int i=0;i<4;i++) sum+=values[i];
    }
    for (;b<blocks;b++) {
        if (sx[b]==255 || sy[b]==255) return asFloat(0x7fc00000);
        sum+=block4(x+16*b,y+16*b)*power(sx[b]+sy[b]-256);
    }
    return sum;
}

// gocc: mxDot32Wide(x unsafe.Pointer, sx unsafe.Pointer, y unsafe.Pointer, blocks int, w int) float32
float mxDot32Wide(const uint8_t *x,const uint8_t *sx,const float *y,long blocks,long w) {
    if (w==4) return mixedDot(x,sx,y,blocks,4);
    return mixedDot(x,sx,y,blocks,8);
}

INLINE __m512 expand16(__m128i x) {
    __m128i codes=_mm_unpacklo_epi8(x,_mm_srli_epi16(x,4));
    // VPERMPS reads only the low four index bits. The table contains
    // every E2M1 bit pattern, including both signed zeros.
    __m512 table=_mm512_setr_ps(0,.5,1,1.5,2,3,4,6,-0.0,-.5,-1,-1.5,-2,-3,-4,-6);
    return _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(codes),table);
}

// gocc: packedDot32Wide(x unsafe.Pointer, y unsafe.Pointer, n int) float32
float packedDot32Wide(const uint8_t *x,const float *y,long n) {
    #pragma clang fp contract(off)
    __m512 acc=_mm512_setzero_ps();
    long i=0;
    for (;i+16<=n;i+=16)
        acc+=expand16(_mm_loadl_epi64((const __m128i *)(x+i/2)))*_mm512_loadu_ps(y+i);
    // Go supplies multiples of eight. A final half-vector needs exactly
    // four packed bytes and eight query values, with zeroed upper lanes.
    if (i<n)
        acc+=expand16(_mm_loadu_si32(x+i/2))*_mm512_maskz_loadu_ps(0xff,y+i);
    return _mm512_reduce_add_ps(acc);
}
