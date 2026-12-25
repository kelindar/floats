#include <stdint.h>
#ifdef __aarch64__
#include <arm_neon.h>
#else
#include <immintrin.h>
#endif
#include "narrow.h"

#define INLINE static inline __attribute__((always_inline))
typedef uint8_t bytes16 __attribute__((ext_vector_type(16)));
typedef int16_t shorts __attribute__((ext_vector_type(16)));
typedef uint16_t words __attribute__((ext_vector_type(8)));
typedef _Float16 half8 __attribute__((ext_vector_type(8)));

INLINE bytes16 lookup(bytes16 table, bytes16 ix) {
#ifdef __aarch64__
    return vqtbl1q_u8(table, ix);
#else
    return (bytes16)_mm_shuffle_epi8((__m128i)table, (__m128i)ix);
#endif
}

// E2M1 values multiplied by two are small signed integers. Products of
// corresponding high and low nibbles fit in a signed 16-bit lane.
INLINE shorts units(bytes16 ix) {
    const bytes16 table = {0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
    typedef int8_t signed16 __attribute__((ext_vector_type(16)));
    return __builtin_convertvector((signed16)lookup(table, ix), shorts);
}

INLINE shorts pairs(const uint8_t *x, const uint8_t *y) {
    bytes16 a,b;
    __builtin_memcpy(&a,x,16);
    __builtin_memcpy(&b,y,16);
    return units(a&15)*units(b&15) + units(a>>4)*units(b>>4);
}

INLINE float block4(const uint8_t *x, const uint8_t *y) {
    return __builtin_reduce_add(pairs(x,y)) * 0.25f;
}

INLINE float total8(floats8 v) {
    __auto_type a = v.lo+v.hi;
    __auto_type b = a.lo+a.hi;
    return b[0]+b[1];
}

// gocc: packedDotSIMD(x unsafe.Pointer, y unsafe.Pointer, n int) float32
float packedDotSIMD(const uint8_t *x, const uint8_t *y, long n) {
    floats8 sum = 0;
    for (long i=0; i<n; i+=32) {
        shorts p = pairs(x+i/2,y+i/2);
        sum += __builtin_convertvector(p.lo+p.hi, floats8);
    }
    return total8(sum)*0.25f;
}

INLINE floats8 read8(const float *src) {
    floats8 v;
    __builtin_memcpy(&v,src,sizeof(v));
    return v;
}

// Expand eight packed values to binary16 high bytes, preserving signed zero.
INLINE floats8 elements(const uint8_t *src, int w) {
    words h;
    if (w==4) {
        const bytes16 table = {0,0x38,0x3c,0x3e,0x40,0x42,0x44,0x46,
                               0x80,0xb8,0xbc,0xbe,0xc0,0xc2,0xc4,0xc6};
        bytes16 x = 0;
        __builtin_memcpy(&x,src,4);
        bytes16 ix = __builtin_shufflevector(x&15,x>>4,0,16,1,17,2,18,3,19,0,0,0,0,0,0,0,0);
        h = __builtin_convertvector(lookup(table,ix).lo,words)<<8;
    } else {
        bytes8 x;
        __builtin_memcpy(&x,src,8);
        words a = __builtin_convertvector(x,words);
        words mag = a&127;
        h = ((mag==127) ? (words)0x7e00 : mag<<7) | ((a&128)<<8);
    }
    floats8 v = __builtin_convertvector((half8)h,floats8);
    return w==4 ? v : v*256;
}

// gocc: packedDot32SIMD(x unsafe.Pointer, y unsafe.Pointer, n int) float32
float packedDot32SIMD(const uint8_t *x, const float *y, long n) {
    floats8 sum = 0;
    for (long i=0; i<n; i+=8)
        sum += elements(x+i/2,4)*read8(y+i);
    return total8(sum);
}

INLINE float asFloat(uint32_t bits) {
    float f;
    __builtin_memcpy(&f,&bits,4);
    return f;
}

INLINE float scale(uint8_t e) {
    if (e==255) return asFloat(0x7fc00000);
    return e==0 ? 0x1p-127f : asFloat((uint32_t)e<<23);
}

INLINE void quantize(uint8_t *dst,uint8_t *scales,const float *src,long blocks,int w) {
    for (long b=0;b<blocks;b++) {
        lanes peak = 0;
        for (int i=0;i<32;i+=8)
            peak = __builtin_elementwise_max(peak, (lanes)read8(src+i)&0x7fffffff);
        int exp = __builtin_reduce_max(peak)>>23;
        int e = exp-(w==4 ? 2 : 8);
        if (e<0) e=0;
        scales[b] = exp==255 ? 255 : e;
        float inv = asFloat((uint32_t)(254-e)<<23);
        for (int i=0;i<32;i+=8) {
            floats8 v = exp==255 ? (floats8)0 : read8(src+i)*inv;
            float values[8];
            __builtin_memcpy(values,&v,32);
            if (w==4) {
                bytes8 q;
                narrow((uint8_t*)&q, values,8,4,1,126,7,0,0x1p22f);
                __auto_type packed = q.even | (q.odd<<4);
                __builtin_memcpy(dst+i/2,&packed,4);
            } else {
                narrow(dst+i,values,8,8,3,120,126,127,0x1p14f);
            }
        }
        src+=32;
        dst+=w*4;
    }
}

// gocc: mxQuantizeSIMD(dst unsafe.Pointer, scales unsafe.Pointer, src unsafe.Pointer, blocks int, w int)
void mxQuantizeSIMD(uint8_t *dst,uint8_t *scales,const float *src,long blocks,long w) {
    if (w==4) quantize(dst,scales,src,blocks,4);
    else quantize(dst,scales,src,blocks,8);
}

INLINE void dequantize(float *dst,const uint8_t *x,const uint8_t *scales,long blocks,int w) {
    for (long b=0;b<blocks;b++) {
        float s = scale(scales[b]);
        for (int i=0;i<4;i++) {
            floats8 v = elements(x+i*w,w)*s;
            __builtin_memcpy(dst+i*8,&v,32);
        }
        dst+=32;
        x+=w*4;
    }
}

// gocc: mxDequantizeSIMD(dst unsafe.Pointer, x unsafe.Pointer, scales unsafe.Pointer, blocks int, w int)
void mxDequantizeSIMD(float *dst,const uint8_t *x,const uint8_t *scales,long blocks,long w) {
    if (w==4) dequantize(dst,x,scales,blocks,4);
    else dequantize(dst,x,scales,blocks,8);
}

INLINE float block8(const uint8_t *x,const uint8_t *y) {
    floats8 sum = 0;
    for (int i=0;i<32;i+=8)
        sum += elements(x+i,8)*elements(y+i,8);
    return total8(sum);
}

// All E8M0 powers and their products fit in a normal double, including
// code zero. Convert the biased exponent directly to avoid float overflow.
INLINE double power(int exponent) {
    uint64_t bits = (uint64_t)(exponent+1023)<<52;
    double v;
    __builtin_memcpy(&v,&bits,8);
    return v;
}

// gocc: mxDotSIMD(x unsafe.Pointer, sx unsafe.Pointer, y unsafe.Pointer, sy unsafe.Pointer, blocks int, w int) float64
double mxDotSIMD(const uint8_t *x,const uint8_t *sx,const uint8_t *y,const uint8_t *sy,long blocks,long w) {
    double sum=0;
    for (long b=0;b<blocks;b++) {
        float partial = w==4 ? block4(x,y) : block8(x,y);
        if (sx[b]==255 || sy[b]==255) return asFloat(0x7fc00000);
        sum += (double)partial*power(sx[b]+sy[b]-254);
        x+=w*4;
        y+=w*4;
    }
    return sum;
}

INLINE float mixedDot(const uint8_t *x,const uint8_t *sx,const float *y,long blocks,int w) {
    double sum=0;
    for (long b=0;b<blocks;b++) {
        if (sx[b]==255) return asFloat(0x7fc00000);
        // Queries span the full float32 range. Widen before multiplying
        // so a small block scale can bring large products back into range.
        typedef double doubles8 __attribute__((ext_vector_type(8)));
        doubles8 partial=0;
        for (int i=0;i<4;i++) {
            doubles8 a = __builtin_convertvector(elements(x+i*w,w), doubles8);
            doubles8 q = __builtin_convertvector(read8(y+i*8), doubles8);
            partial += a*q;
        }
        __auto_type four = partial.lo + partial.hi;
        __auto_type two = four.lo + four.hi;
        sum += (two[0]+two[1])*power(sx[b]-127);
        x+=w*4;
        y+=32;
    }
    return sum;
}

// gocc: mxDot32SIMD(x unsafe.Pointer, sx unsafe.Pointer, y unsafe.Pointer, blocks int, w int) float32
float mxDot32SIMD(const uint8_t *x,const uint8_t *sx,const float *y,long blocks,long w) {
    if (w==4) return mixedDot(x,sx,y,blocks,4);
    return mixedDot(x,sx,y,blocks,8);
}

// gocc: packedEncodeSIMD(dst unsafe.Pointer, src unsafe.Pointer, n int)
void packedEncodeSIMD(uint8_t *dst, const float *src, long n) {
    for (long i=0; i<n; i+=8) {
        bytes8 q;
        narrow((uint8_t*)&q, src+i, 8, 4, 1, 126, 7, 0, 0x1p22f);
        __auto_type packed = q.even | (q.odd<<4);
        __builtin_memcpy(dst+i/2, &packed, 4);
    }
}

// gocc: packedDecodeSIMD(dst unsafe.Pointer, src unsafe.Pointer, n int)
void packedDecodeSIMD(float *dst, const uint8_t *src, long n) {
    for (long i=0; i<n; i+=8) {
        floats8 v = elements(src+i/2,4);
        __builtin_memcpy(dst+i, &v, sizeof(v));
    }
}

// A nil scale pointer denotes packed, unscaled E2M1. Each iteration reads
// eight elements, so a group never crosses a 32-element scale boundary.
INLINE floats8 scaled(const uint8_t *data, const uint8_t *scales, long i, int w) {
    floats8 v = elements(data+i*w,w);
    return scales ? v * scale(scales[i/4]) : v;
}

typedef double wide8 __attribute__((ext_vector_type(8)));
INLINE double totalWide(const wide8 *v) {
    __auto_type four = v->lo+v->hi;
    __auto_type two = four.lo+four.hi;
    return two[0]+two[1];
}

// gocc: compactSumSIMD(x unsafe.Pointer, sx unsafe.Pointer, groups int, w int) float64
double compactSumSIMD(const uint8_t *x, const uint8_t *sx, long groups, long w) {
    wide8 sum = 0;
    for (long i=0;i<groups;i++)
        sum += __builtin_convertvector(scaled(x,sx,i,w),wide8);
    return totalWide(&sum);
}

// gocc: compactDistanceSIMD(x unsafe.Pointer, sx unsafe.Pointer, y unsafe.Pointer, sy unsafe.Pointer, groups int, w int) float64
double compactDistanceSIMD(const uint8_t *x,const uint8_t *sx,const uint8_t *y,const uint8_t *sy,long groups,long w) {
    wide8 sum = 0;
    for (long i=0;i<groups;i++) {
        wide8 a = __builtin_convertvector(scaled(x,sx,i,w),wide8);
        wide8 b = __builtin_convertvector(scaled(y,sy,i,w),wide8);
        wide8 d = a-b;
        sum += d*d;
    }
    return totalWide(&sum);
}

// gocc: compactMinMaxSIMD(out unsafe.Pointer, x unsafe.Pointer, sx unsafe.Pointer, groups int, w int)
void compactMinMaxSIMD(float *out,const uint8_t *x,const uint8_t *sx,long groups,long w) {
    // Signed keys order negative zero before positive zero. Any NaN sorts
    // outside the numeric range, and the Go caller propagates it to both ends.
    lanes lo = 0x7fffffff, hi = -2147483647-1;
    for (long i=0;i<groups;i++) {
        lanes bits = (lanes)scaled(x,sx,i,w);
        lanes key = bits ^ ((bits >> 31) & 0x7fffffff);
        lo = __builtin_elementwise_min(lo,key);
        hi = __builtin_elementwise_max(hi,key);
    }
    int a = __builtin_reduce_min(lo), b = __builtin_reduce_max(hi);
    out[0] = asFloat(a ^ ((a >> 31) & 0x7fffffff));
    out[1] = asFloat(b ^ ((b >> 31) & 0x7fffffff));
}
