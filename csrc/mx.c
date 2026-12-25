#include <stdint.h>
#ifdef __aarch64__
#include <arm_neon.h>
#else
#include <immintrin.h>
#endif
#include "narrow.h"
#include "expand.h"

#define INLINE static inline __attribute__((always_inline))
typedef uint8_t bytes16 __attribute__((ext_vector_type(16)));
typedef int8_t signed16 __attribute__((ext_vector_type(16)));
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
INLINE signed16 units(bytes16 ix) {
    const bytes16 table = {0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
    return (signed16)lookup(table, ix);
}

INLINE shorts wideUnits(bytes16 ix) {
    return __builtin_convertvector(units(ix), shorts);
}

INLINE shorts pairs(const uint8_t *x, const uint8_t *y) {
    bytes16 a,b;
    __builtin_memcpy(&a,x,16);
    __builtin_memcpy(&b,y,16);
    return wideUnits(a&15)*wideUnits(b&15) + wideUnits(a>>4)*wideUnits(b>>4);
}

// Squares of doubled E2M1 values fit in unsigned bytes, including
// 12*12. Both signs share the same square. Widen before adding.
INLINE shorts squares4(const uint8_t *x) {
    const bytes16 table={0,1,4,9,16,36,64,144,0,1,4,9,16,36,64,144};
    bytes16 a;
    __builtin_memcpy(&a,x,16);
    return __builtin_convertvector(lookup(table,a&15),shorts)
         + __builtin_convertvector(lookup(table,a>>4),shorts);
}

INLINE float block4(const uint8_t *x, const uint8_t *y) {
#ifdef __aarch64__
    return __builtin_reduce_add(pairs(x,y)) * 0.25f;
#else
    // VPMADDWD sums adjacent products directly into 32-bit lanes.
    bytes16 a,b;
    __builtin_memcpy(&a,x,16);
    __builtin_memcpy(&b,y,16);
    lanes lo = (lanes)_mm256_madd_epi16((__m256i)wideUnits(a&15),(__m256i)wideUnits(b&15));
    lanes hi = (lanes)_mm256_madd_epi16((__m256i)wideUnits(a>>4),(__m256i)wideUnits(b>>4));
    return __builtin_reduce_add(lo+hi) * 0.25f;
#endif
}

INLINE float total8(floats8 v) {
    __auto_type a = v.lo+v.hi;
    __auto_type b = a.lo+a.hi;
    return b[0]+b[1];
}

INLINE float packedDot(const uint8_t *x,const uint8_t *y,long n,int self) {
    floats8 sum = 0;
    for (long i=0; i<n; i+=32) {
        shorts p = self ? squares4(x+i/2) : pairs(x+i/2,y+i/2);
        sum += __builtin_convertvector(p.lo+p.hi, floats8);
    }
    return total8(sum)*0.25f;
}

// gocc: packedDotSIMD(x unsafe.Pointer, y unsafe.Pointer, n int) float32
float packedDotSIMD(const uint8_t *x, const uint8_t *y, long n) {
    if (x==y) return packedDot(x,x,n,1);
    return packedDot(x,y,n,0);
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
        // Same signed expansion as expand8x16 for a single 8-lane group.
        typedef int8_t codes8 __attribute__((ext_vector_type(8)));
        codes8 x;
        __builtin_memcpy(&x,src,8);
        words a=__builtin_convertvector(x,words);
        h = ((a<<7)&0xbfff) ^ (((a&127)==127)&0x4180);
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
        if (w==8) {
            for (int i=0;i<32;i+=16) {
                halves16 h=expand8x16(x+i);
                // Applying 256 to the scale itself can overflow.
                floats8 a=(__builtin_convertvector(h.lo,floats8)*256)*s;
                floats8 b=(__builtin_convertvector(h.hi,floats8)*256)*s;
                __builtin_memcpy(dst+i,&a,32);
                __builtin_memcpy(dst+i+8,&b,32);
            }
        } else {
            for (int i=0;i<32;i+=8) {
                floats8 v=elements(x+i/2,4)*s;
                __builtin_memcpy(dst+i,&v,32);
            }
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
    for (int i=0;i<32;i+=16) {
        halves16 a=expand8x16(x+i), b=expand8x16(y+i);
        sum += __builtin_convertvector(a.lo,floats8)*__builtin_convertvector(b.lo,floats8);
        sum += __builtin_convertvector(a.hi,floats8)*__builtin_convertvector(b.hi,floats8);
    }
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

INLINE float squareBlock4(const uint8_t *x) {
    return __builtin_reduce_add(squares4(x))*0.25f;
}

INLINE double dotBlocks(const uint8_t *x,const uint8_t *sx,const uint8_t *y,
                        const uint8_t *sy,long blocks,int w,int self) {
    double sum=0;
    for (long b=0;b<blocks;b++) {
        if (sx[b]==255 || sy[b]==255) return asFloat(0x7fc00000);
        float partial;
        if (w==4) partial=self ? squareBlock4(x) : block4(x,y);
        else partial=block8(x,y);
        // Each expanded FP8 operand carries a factor of 2^-8.
        sum += (double)partial*power(sx[b]+sy[b]-254+(w==8 ? 16 : 0));
        x+=w*4;
        y+=w*4;
    }
    return sum;
}

// gocc: mxDotSIMD(x unsafe.Pointer, sx unsafe.Pointer, y unsafe.Pointer, sy unsafe.Pointer, blocks int, w int) float64
double mxDotSIMD(const uint8_t *x,const uint8_t *sx,const uint8_t *y,const uint8_t *sy,long blocks,long w) {
    // Norm and Normalize reuse the payload. Two views can share that
    // payload but have distinct scales, so always apply both scales.
    if (x==y) return dotBlocks(x,sx,x,sy,blocks,w,1);
    return dotBlocks(x,sx,y,sy,blocks,w,0);
}

typedef double wide8 __attribute__((ext_vector_type(8)));
INLINE double totalWide(const wide8 *v) {
    __auto_type four = v->lo+v->hi;
    __auto_type two = four.lo+four.hi;
    return two[0]+two[1];
}

INLINE float mixedDot(const uint8_t *x,const uint8_t *sx,const float *y,long blocks,int w) {
    double sum=0;
    for (long b=0;b<blocks;b++) {
        if (sx[b]==255) return asFloat(0x7fc00000);
        // Queries span the full float32 range. Widen before multiplying
        // so a small block scale can bring large products back into range.
        wide8 partial=0;
        if (w==4) {
            // One lookup per nibble position for the entire block. Interleave
            // while still in bytes, then widen the exact half-units directly.
            bytes16 packed;
            __builtin_memcpy(&packed,x,16);
            signed16 lo=units(packed&15), hi=units(packed>>4);
            signed16 a=__builtin_shufflevector(lo,hi,0,16,1,17,2,18,3,19,4,20,5,21,6,22,7,23);
            signed16 b=__builtin_shufflevector(lo,hi,8,24,9,25,10,26,11,27,12,28,13,29,14,30,15,31);
            partial = __builtin_convertvector(a.lo,wide8) * __builtin_convertvector(read8(y),wide8);
            partial += __builtin_convertvector(a.hi,wide8) * __builtin_convertvector(read8(y+8),wide8);
            partial += __builtin_convertvector(b.lo,wide8) * __builtin_convertvector(read8(y+16),wide8);
            partial += __builtin_convertvector(b.hi,wide8) * __builtin_convertvector(read8(y+24),wide8);
        } else {
            for (int i=0;i<32;i+=16) {
                halves16 h=expand8x16(x+i);
                partial += __builtin_convertvector(h.lo,wide8) * __builtin_convertvector(read8(y+i),wide8);
                partial += __builtin_convertvector(h.hi,wide8) * __builtin_convertvector(read8(y+i+8),wide8);
            }
        }
        // FP4 units are doubled, FP8 halves are divided by 256.
        sum += totalWide(&partial)*power(sx[b]-127+(w==4 ? -1 : 8));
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

// gocc: compactSumSIMD(x unsafe.Pointer, sx unsafe.Pointer, groups int, w int) float64
double compactSumSIMD(const uint8_t *x, const uint8_t *sx, long groups, long w) {
    if (!sx) {
        // Sum exact signed half-units. Each group of 32 fits in int16.
        int64_t sum=0;
        long i=0;
        for (;i+4<=groups;i+=4) {
            bytes16 a;
            __builtin_memcpy(&a,x+i*4,16);
            sum += __builtin_reduce_add(wideUnits(a&15)+wideUnits(a>>4));
        }
        double result=sum*0.5;
        for (;i<groups;i++) result+=total8(elements(x+i*4,4));
        return result;
    }
    wide8 sum = 0;
    if (w==8) {
        for (long i=0;i<groups;i+=2) {
            halves16 h=expand8x16(x+i*8);
            float s=scale(sx[i/4]);
            sum+=__builtin_convertvector((__builtin_convertvector(h.lo,floats8)*256)*s,wide8);
            sum+=__builtin_convertvector((__builtin_convertvector(h.hi,floats8)*256)*s,wide8);
        }
    } else {
        for (long i=0;i<groups;i++)
            sum += __builtin_convertvector(scaled(x,sx,i,4),wide8);
    }
    return totalWide(&sum);
}

// gocc: compactDistanceSIMD(x unsafe.Pointer, sx unsafe.Pointer, y unsafe.Pointer, sy unsafe.Pointer, groups int, w int) float64
double compactDistanceSIMD(const uint8_t *x,const uint8_t *sx,const uint8_t *y,const uint8_t *sy,long groups,long w) {
    if (!sx) {
        // At most 32 * (2 * 12)^2 = 18432 per packed block.
        int64_t sum=0;
        long i=0;
        for (;i+4<=groups;i+=4) {
            bytes16 a,b;
            __builtin_memcpy(&a,x+i*4,16);
            __builtin_memcpy(&b,y+i*4,16);
            shorts lo=wideUnits(a&15)-wideUnits(b&15);
            shorts hi=wideUnits(a>>4)-wideUnits(b>>4);
            sum+=__builtin_reduce_add(lo*lo+hi*hi);
        }
        double result=sum*0.25;
        for (;i<groups;i++) {
            floats8 d=elements(x+i*4,4)-elements(y+i*4,4);
            result+=total8(d*d);
        }
        return result;
    }
    wide8 sum = 0;
    for (long i=0;i<groups;i++) {
        wide8 a = __builtin_convertvector(scaled(x,sx,i,w),wide8);
        wide8 b = __builtin_convertvector(scaled(y,sy,i,w),wide8);
        wide8 d = a-b;
        sum += d*d;
    }
    return totalWide(&sum);
}

// Order the 16 E2M1 codes as signed bytes. The two zeros have
// adjacent keys (-1 and 0), so ties preserve the sign of each extreme.
INLINE void packedMinMax(float *out,const uint8_t *x,long groups) {
    const bytes16 keys={0,1,2,3,4,5,6,7,-1,-2,-3,-4,-5,-6,-7,-8};
    signed16 lo=7,hi=-8;
    for (long i=0;i<groups;i+=4) {
        bytes16 packed;
        // The last load can overlap the preceding one. Min and max are
        // idempotent, and the caller guarantees at least 16 bytes.
        long start=i+4>groups ? groups-4 : i;
        __builtin_memcpy(&packed,x+start*4,16);
        signed16 a=(signed16)lookup(keys,packed&15);
        signed16 b=(signed16)lookup(keys,packed>>4);
        lo=__builtin_elementwise_min(lo,__builtin_elementwise_min(a,b));
        hi=__builtin_elementwise_max(hi,__builtin_elementwise_max(a,b));
    }
    int a=__builtin_reduce_min(lo),b=__builtin_reduce_max(hi);
    uint8_t low=(a^((a>>31)&7))&15;
    uint8_t high=(b^((b>>31)&7))&15;
    uint8_t pair[4]={low | (high<<4)};
    floats8 v=elements(pair,4);
    out[0]=v[0];
    out[1]=v[1];
}

// gocc: compactMinMaxSIMD(out unsafe.Pointer, x unsafe.Pointer, sx unsafe.Pointer, groups int, w int)
void compactMinMaxSIMD(float *out,const uint8_t *x,const uint8_t *sx,long groups,long w) {
    if (!sx && groups>=4) {
        packedMinMax(out,x,groups);
        return;
    }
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

// Round just the sixteen possible inputs in Go. Apply that mapping to both
// nibbles with byte shuffles, including for nonfinite scale factors.
// gocc: packedScaleSIMD(data unsafe.Pointer, table unsafe.Pointer, blocks int)
void packedScaleSIMD(uint8_t *data,const uint8_t *table,long blocks) {
    bytes16 t;
    __builtin_memcpy(&t,table,16);
    for (long b=0;b<blocks;b++) {
        bytes16 x;
        __builtin_memcpy(&x,data+16*b,16);
        x=lookup(t,x&15) | (lookup(t,x>>4)<<4);
        __builtin_memcpy(data+16*b,&x,16);
    }
}

// Keep the intermediate values of one block local. The order of the
// multiplications matters for subnormal and overflowing decoded values.
INLINE void rescale(uint8_t *data,uint8_t *scales,long blocks,float factor,int w) {
    for (long b=0;b<blocks;b++) {
        float values[32];
        dequantize(values,data,scales+b,1,w);
        for (int i=0;i<32;i+=8) {
            floats8 v=read8(values+i)*factor;
            __builtin_memcpy(values+i,&v,32);
        }
        quantize(data,scales+b,values,1,w);
        data+=w*4;
    }
}

// gocc: mxScaleSIMD(data unsafe.Pointer, scales unsafe.Pointer, blocks int, factor float32, w int)
void mxScaleSIMD(uint8_t *data,uint8_t *scales,long blocks,float factor,long w) {
    if (w==4) rescale(data,scales,blocks,factor,4);
    else rescale(data,scales,blocks,factor,8);
}

// gocc: normalizeWideSIMD(dst unsafe.Pointer, n int, inv float64)
void normalizeWideSIMD(float *dst,long n,double inv) {
    for (long i=0;i<n;i+=8) {
        wide8 v=__builtin_convertvector(read8(dst+i),wide8)*inv;
        floats8 out=__builtin_convertvector(v,floats8);
        __builtin_memcpy(dst+i,&out,32);
    }
}

// Compute all three products while the expanded block is in registers.
// Keep the same reduction order and double-precision scale products as Dot.
INLINE void cosineBlocks(double *out,const uint8_t *x,const uint8_t *sx,
                         const uint8_t *y,const uint8_t *sy,long blocks,int w) {
    double xy=0,xx=0,yy=0;
    for (long i=0;i<blocks;i++) {
        int ex=sx[i], ey=sy[i];
        if (ex==255 || ey==255) {
            xy=asFloat(0x7fc00000);
            break;
        }
        int bias=w==4 ? 127 : 119;
        ex-=bias;
        ey-=bias;
        xy += (w==4 ? block4(x,y) : block8(x,y))*power(ex+ey);
        xx += (w==4 ? block4(x,x) : block8(x,x))*power(ex+ex);
        yy += (w==4 ? block4(y,y) : block8(y,y))*power(ey+ey);
        x+=4*w;
        y+=4*w;
    }
    out[0]=xy;
    out[1]=xx;
    out[2]=yy;
}

// gocc: mxCosine4SIMD(out unsafe.Pointer, x unsafe.Pointer, sx unsafe.Pointer, y unsafe.Pointer, sy unsafe.Pointer, blocks int)
void mxCosine4SIMD(double *out,const uint8_t *x,const uint8_t *sx,
                   const uint8_t *y,const uint8_t *sy,long blocks) {
    cosineBlocks(out,x,sx,y,sy,blocks,4);
}

// gocc: mxCosine8SIMD(out unsafe.Pointer, x unsafe.Pointer, sx unsafe.Pointer, y unsafe.Pointer, sy unsafe.Pointer, blocks int)
void mxCosine8SIMD(double *out,const uint8_t *x,const uint8_t *sx,
                   const uint8_t *y,const uint8_t *sy,long blocks) {
    cosineBlocks(out,x,sx,y,sy,blocks,8);
}
