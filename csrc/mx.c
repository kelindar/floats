#include "search.h"
#include "narrow.h"
#include "expand.h"

INLINE shorts pairs(const uint8_t *x, const uint8_t *y) {
    bytes16 a,b;
    __builtin_memcpy(&a,x,16);
    __builtin_memcpy(&b,y,16);
    return wideUnits(a&15)*wideUnits(b&15) + wideUnits(a>>4)*wideUnits(b>>4);
}

#ifdef __aarch64__
INLINE int block4(const uint8_t *x, const uint8_t *y) {
    return __builtin_reduce_add(pairs(x,y));
}
#endif

// Squares of doubled E2M1 values fit in unsigned bytes, including
// 12*12. Both signs share the same square. Widen before adding.
INLINE shorts squares4(const uint8_t *x) {
    const bytes16 table={0,1,4,9,16,36,64,144,0,1,4,9,16,36,64,144};
    bytes16 a;
    __builtin_memcpy(&a,x,16);
    return __builtin_convertvector(lookup(table,a&15),shorts)
         + __builtin_convertvector(lookup(table,a>>4),shorts);
}

INLINE float total8(floats8 v) {
    __auto_type a = v.lo+v.hi;
    __auto_type b = a.lo+a.hi;
    return b[0]+b[1];
}

#ifndef __aarch64__
// VPMADDUBSW takes an unsigned left operand. Transfer its signs to
// the right operand while both nibbles are still packed.
INLINE __m256i byteProducts(__m256i a, __m256i b) {
    __m256i u=_mm256_shuffle_epi8(_mm256_broadcastsi128_si256((__m128i)magnitudes),a);
    __m256i v=_mm256_shuffle_epi8(_mm256_broadcastsi128_si256((__m128i)signedUnits),b);
    return _mm256_maddubs_epi16(u,v);
}

INLINE __m256i packed64(const uint8_t *x,const uint8_t *y) {
    __m256i a=_mm256_loadu_si256((const __m256i*)x);
    __m256i b=_mm256_loadu_si256((const __m256i*)y);
    b ^= a & _mm256_set1_epi8((char)0x88);
    __m256i mask=_mm256_set1_epi8(15);
    __m256i lo=byteProducts(a&mask,b&mask);
    __m256i hi=byteProducts(_mm256_srli_epi16(a,4)&mask,_mm256_srli_epi16(b,4)&mask);
    return _mm256_add_epi16(lo,hi);
}
#endif

// Accumulate in half-units squared. In a chunk of 2048 elements
// each signed 16-bit lane sums at most 128 * 12 * 12 = 18432.
// Widen before reducing and round only once for the entire vector.
INLINE double packedDot(const uint8_t *x,const uint8_t *y,long n,int self) {
    int64_t sum=0;
    for (long start=0;start<n;start+=2048) {
        long end=start+2048<n ? start+2048 : n;
        shorts partial=0;
        if (self) {
            for (long i=start;i<end;i+=32) partial+=squares4(x+i/2);
        } else {
            long i=start;
#ifndef __aarch64__
            for (;i+64<=end;i+=64) partial+=(shorts)packed64(x+i/2,y+i/2);
#endif
            for (;i<end;i+=32) partial+=pairs(x+i/2,y+i/2);
        }
        sum += __builtin_reduce_add(__builtin_convertvector(partial.lo,lanes)
                                  + __builtin_convertvector(partial.hi,lanes));
    }
    return (double)sum*0.25;
}

// gocc: packedDotSIMD(x unsafe.Pointer, y unsafe.Pointer, n int) float64
double packedDotSIMD(const uint8_t *x, const uint8_t *y, long n) {
    if (x==y) return packedDot(x,x,n,1);
    return packedDot(x,y,n,0);
}

// Every E2M1 value has a zero low byte in binary16.
static const bytes16 high4 = {0,0x38,0x3c,0x3e,0x40,0x42,0x44,0x46,
                              0x80,0xb8,0xbc,0xbe,0xc0,0xc2,0xc4,0xc6};

// Expand eight packed values to binary16 high bytes, preserving signed zero.
INLINE floats8 elements(const uint8_t *src, int w) {
    words h;
    if (w==4) {
        bytes16 x = 0;
        __builtin_memcpy(&x,src,4);
        bytes16 ix = __builtin_shufflevector(x&15,x>>4,0,16,1,17,2,18,3,19,0,0,0,0,0,0,0,0);
        h = __builtin_convertvector(lookup(high4,ix).lo,words)<<8;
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

// Expand one block with two byte lookups. Interleave before widening
// so the query can be read in its original order.
INLINE void expandBlock4(const uint8_t *x, floats8 *a, floats8 *b, floats8 *c, floats8 *d) {
    bytes16 packed;
    __builtin_memcpy(&packed,x,16);
    bytes16 lo=lookup(high4,packed&15), hi=lookup(high4,packed>>4);
    bytes16 first=__builtin_shufflevector(lo,hi,0,16,1,17,2,18,3,19,4,20,5,21,6,22,7,23);
    bytes16 last=__builtin_shufflevector(lo,hi,8,24,9,25,10,26,11,27,12,28,13,29,14,30,15,31);
    *a=__builtin_convertvector((half8)(__builtin_convertvector(first.lo,words)<<8),floats8);
    *b=__builtin_convertvector((half8)(__builtin_convertvector(first.hi,words)<<8),floats8);
    *c=__builtin_convertvector((half8)(__builtin_convertvector(last.lo,words)<<8),floats8);
    *d=__builtin_convertvector((half8)(__builtin_convertvector(last.hi,words)<<8),floats8);
}

// gocc: packedDot32SIMD(x unsafe.Pointer, y unsafe.Pointer, n int) float32
float packedDot32SIMD(const uint8_t *x, const float *y, long n) {
    // Keep two independent eight-lane sums, matching the 16-lane kernel.
    floats8 lo=0, hi=0;
    long i=0;
    for (; i+32<=n;i+=32) {
        floats8 a,b,c,d;
        expandBlock4(x+i/2,&a,&b,&c,&d);
        lo += a*read8(y+i);
        hi += b*read8(y+i+8);
        lo += c*read8(y+i+16);
        hi += d*read8(y+i+24);
    }
    floats8 sum=lo+hi;
    for (; i<n; i+=8) sum += elements(x+i/2,4)*read8(y+i);
    return total8(sum);
}

INLINE float scale(uint8_t e) {
    if (e==255) return asFloat(0x7fc00000);
    return e==0 ? 0x1p-127f : asFloat((uint32_t)e<<23);
}

INLINE lanes rounded(floats8 x,int w,int shared) {
    if (w==4) return narrowLanes((lanes)x,4,1,126,7,0,0x1p22f,shared);
    return narrowLanes((lanes)x,8,3,120,126,127,0x1p14f,shared);
}

INLINE void storeBlock(uint8_t *dst,lanes a,lanes b,lanes c,lanes d,int w) {
#ifdef __aarch64__
    bytes32 codes;
    codes.lo.lo=__builtin_convertvector(a,bytes8);
    codes.lo.hi=__builtin_convertvector(b,bytes8);
    codes.hi.lo=__builtin_convertvector(c,bytes8);
    codes.hi.hi=__builtin_convertvector(d,bytes8);
    if (w==4) {
        bytes16 packed=codes.even|(codes.odd<<4);
        __builtin_memcpy(dst,&packed,16);
    } else __builtin_memcpy(dst,&codes,32);
#else
    // Pack lane-wise, then restore the input order across the AVX2 halves.
    a&=255; b&=255; c&=255; d&=255;
    __m256i ab=_mm256_packs_epi32((__m256i)a,(__m256i)b);
    __m256i cd=_mm256_packs_epi32((__m256i)c,(__m256i)d);
    __m256i codes=_mm256_packus_epi16(ab,cd);
    codes=_mm256_permutevar8x32_epi32(codes,_mm256_setr_epi32(0,4,1,5,2,6,3,7));
    if (w==4) {
        // Multiply each adjacent pair by [1,16] and add into one byte.
        __m256i pairs=_mm256_maddubs_epi16(codes,_mm256_set1_epi16(0x1001));
        __m128i packed=_mm_packus_epi16(_mm256_castsi256_si128(pairs),_mm256_extracti128_si256(pairs,1));
        _mm_storeu_si128((__m128i*)dst,packed);
    } else _mm256_storeu_si256((__m256i*)dst,codes);
#endif
}

INLINE void encodeBlock(uint8_t *dst,const float *src,float inv,int w,int shared) {
    lanes a=rounded(read8(src)*inv,w,shared);
    lanes b=rounded(read8(src+8)*inv,w,shared);
    lanes c=rounded(read8(src+16)*inv,w,shared);
    lanes d=rounded(read8(src+24)*inv,w,shared);
    storeBlock(dst,a,b,c,d,w);
}

INLINE void quantize(uint8_t *dst,uint8_t *scales,const float *src,long blocks,int w) {
    for (long b=0;b<blocks;b++) {
        lanes peak = 0;
        for (int i=0;i<32;i+=8)
            peak = __builtin_elementwise_max(peak, (lanes)read8(src+i)&0x7fffffff);
        int exp = __builtin_reduce_max(peak)>>23;
        if (exp==255) {
            scales[b]=255;
            bytes16 zeros=0;
            __builtin_memcpy(dst,&zeros,16);
            if (w==8) __builtin_memcpy(dst+16,&zeros,16);
        } else {
            int e = exp-(w==4 ? 2 : 8);
            if (e<0) e=0;
            scales[b]=e;
            float inv=asFloat((uint32_t)(254-e)<<23);
            encodeBlock(dst,src,inv,w,1);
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

INLINE void decodeBlock4(float *dst,const uint8_t *x,float scale) {
    floats8 a,b,c,d;
    expandBlock4(x,&a,&b,&c,&d);
    a*=scale; b*=scale; c*=scale; d*=scale;
    __builtin_memcpy(dst,&a,32);
    __builtin_memcpy(dst+8,&b,32);
    __builtin_memcpy(dst+16,&c,32);
    __builtin_memcpy(dst+24,&d,32);
}

INLINE void decodeBlock8(float *dst,const uint8_t *x,float adjust,float s) {
    for (int i=0;i<32;i+=16) {
        halves16 h=expand8x16(x+i);
        floats8 a=(__builtin_convertvector(h.lo,floats8)*adjust)*s;
        floats8 b=(__builtin_convertvector(h.hi,floats8)*adjust)*s;
        __builtin_memcpy(dst+i,&a,32);
        __builtin_memcpy(dst+i+8,&b,32);
    }
}

INLINE void dequantize(float *dst,const uint8_t *x,const uint8_t *scales,long blocks,int w) {
    for (long b=0;b<blocks;b++) {
        float s = scale(scales[b]);
        // A reserved scale overrides the payload, even a negative NaN.
        if (scales[b]==255) {
            for (int i=0;i<32;i++) dst[i]=s;
        } else if (w==8) {
            // Fold the expansion factor into the block scale only
            // when the adjusted exponent still fits in float32.
            if (scales[b]<=246) decodeBlock8(dst,x,1,asFloat(((uint32_t)scales[b]+8)<<23));
            else decodeBlock8(dst,x,256,s);
        } else {
            decodeBlock4(dst,x,s);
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

INLINE float dotBlock8(const uint8_t *x,const uint8_t *y,bytes32 *peak) {
    halves16 a,b,c,d;
    dotInput8(x,peak,&a,&b);
    dotInput8(y,peak,&c,&d);
    floats8 sum=__builtin_convertvector(a.lo,floats8)*__builtin_convertvector(c.lo,floats8);
    sum+=__builtin_convertvector(a.hi,floats8)*__builtin_convertvector(c.hi,floats8);
    sum+=__builtin_convertvector(b.lo,floats8)*__builtin_convertvector(d.lo,floats8);
    sum+=__builtin_convertvector(b.hi,floats8)*__builtin_convertvector(d.hi,floats8);
    return total8(sum);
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

INLINE double dotBlocks(const uint8_t *x,const uint8_t *sx,const uint8_t *y,
                        const uint8_t *sy,long blocks,int w,int self) {
    bytes32 peak=0;
    double sum=0;
    for (long b=0;b<blocks;b++) {
        if (sx[b]==255 || sy[b]==255) return asFloat(0x7fc00000);
        double partial;
        if (w==4) partial=self ? __builtin_reduce_add(squares4(x)) : block4(x,y);
        else partial=dotBlock8(x,y,&peak);
        // FP4 half-units are doubled, FP8 halves are divided by 256.
        sum += partial*power(sx[b]+sy[b]-(w==4 ? 256 : 238));
        x+=w*4;
        y+=w*4;
    }
    if (__builtin_reduce_max(peak)==127) return asFloat(0x7fc00000);
    return sum;
}

#ifndef __aarch64__
// Each 128-bit half of a packed64 result belongs to one MX block.
INLINE double pairedDot4(const uint8_t *x,const uint8_t *sx,const uint8_t *y,
                         const uint8_t *sy,long blocks) {
    double sum=0;
    long b=0;
    for (;b+2<=blocks;b+=2) {
        if (sx[b]==255 || sy[b]==255 || sx[b+1]==255 || sy[b+1]==255)
            return asFloat(0x7fc00000);
        lanes v=(lanes)_mm256_madd_epi16(packed64(x+16*b,y+16*b),_mm256_set1_epi16(1));
        sum+=__builtin_reduce_add(v.lo)*power(sx[b]+sy[b]-256);
        sum+=__builtin_reduce_add(v.hi)*power(sx[b+1]+sy[b+1]-256);
    }
    if (b<blocks) sum+=dotBlocks(x+16*b,sx+b,y+16*b,sy+b,1,4,0);
    return sum;
}
#endif

// gocc: mxDotSIMD(x unsafe.Pointer, sx unsafe.Pointer, y unsafe.Pointer, sy unsafe.Pointer, blocks int, w int) float64
double mxDotSIMD(const uint8_t *x,const uint8_t *sx,const uint8_t *y,const uint8_t *sy,long blocks,long w) {
    // Norm and Normalize reuse the payload. Two views can share that
    // payload but have distinct scales, so always apply both scales.
    if (x==y) return dotBlocks(x,sx,x,sy,blocks,w,1);
#ifndef __aarch64__
    if (w==4) return pairedDot4(x,sx,y,sy,blocks);
#endif
    return dotBlocks(x,sx,y,sy,blocks,w,0);
}

// gocc: mxDot32SIMD(x unsafe.Pointer, sx unsafe.Pointer, y unsafe.Pointer, blocks int, w int) float32
float mxDot32SIMD(const uint8_t *x,const uint8_t *sx,const float *y,long blocks,long w) {
    if (w==4) return mixedDot(x,sx,y,blocks,4);
    return mixedDot(x,sx,y,blocks,8);
}

// gocc: packedEncodeSIMD(dst unsafe.Pointer, src unsafe.Pointer, n int)
void packedEncodeSIMD(uint8_t *dst, const float *src, long n) {
    long i=0;
    for (; i+32<=n; i+=32) encodeBlock(dst+i/2,src+i,1,4,0);
    for (; i<n; i+=8) {
        bytes8 q;
        narrow((uint8_t*)&q, src+i, 8, 4, 1, 126, 7, 0, 0x1p22f);
        __auto_type packed = q.even | (q.odd<<4);
        __builtin_memcpy(dst+i/2, &packed, 4);
    }
}

// gocc: packedDecodeSIMD(dst unsafe.Pointer, src unsafe.Pointer, n int)
void packedDecodeSIMD(float *dst, const uint8_t *src, long n) {
    long i=0;
    for (; i+32<=n; i+=32) decodeBlock4(dst+i,src+i/2,1);
    for (; i<n; i+=8) {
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

#ifndef __aarch64__
// Both operands of VPMADDUBSW can use the same absolute differences
// because the maximum magnitude (24) fits in a signed byte.
INLINE __m256i squaredPairs(__m256i a,__m256i b) {
    __m256i table=_mm256_broadcastsi128_si256((__m128i)signedUnits);
    __m256i x=_mm256_shuffle_epi8(table,a),y=_mm256_shuffle_epi8(table,b);
    __m256i d=_mm256_abs_epi8(_mm256_sub_epi8(x,y));
    return _mm256_maddubs_epi16(d,d);
}
#endif

// Differences in half-units lie in [-24,24]. Accumulate squares in
// 32-bit lanes and flush every 2^18 elements, before the sum can overflow.
INLINE double packedDistance(const uint8_t *x,const uint8_t *y,long groups) {
    int64_t sum=0;
    long i=0;
    while (i+4<=groups) {
        long end=i+32768<groups ? i+32768 : groups;
        lanes acc=0;
#ifndef __aarch64__
        const __m256i mask=_mm256_set1_epi8(15);
        for (;i+8<=end;i+=8) {
            __m256i a=_mm256_loadu_si256((const __m256i*)(x+i*4));
            __m256i b=_mm256_loadu_si256((const __m256i*)(y+i*4));
            __m256i lo=squaredPairs(a&mask,b&mask);
            __m256i hi=squaredPairs(_mm256_srli_epi16(a,4)&mask,_mm256_srli_epi16(b,4)&mask);
            __m256i sq=_mm256_add_epi16(lo,hi);
            acc+=(lanes)_mm256_madd_epi16(sq,_mm256_set1_epi16(1));
        }
#endif
        for (;i+4<=end;i+=4) {
            bytes16 a,b;
            __builtin_memcpy(&a,x+i*4,16);
            __builtin_memcpy(&b,y+i*4,16);
            shorts lo=__builtin_convertvector(units(a&15)-units(b&15),shorts);
            shorts hi=__builtin_convertvector(units(a>>4)-units(b>>4),shorts);
            shorts sq=lo*lo+hi*hi;
            acc+=__builtin_convertvector(sq.lo,lanes)+__builtin_convertvector(sq.hi,lanes);
        }
        sum+=__builtin_reduce_add(acc);
    }
    double result=sum*0.25;
    for (;i<groups;i++) {
        floats8 d=elements(x+i*4,4)-elements(y+i*4,4);
        result+=total8(d*d);
    }
    return result;
}

INLINE void addDistance(wide8 *sum,floats8 a,float sa,floats8 b,float sb) {
    wide8 d=__builtin_convertvector(a*sa,wide8)-__builtin_convertvector(b*sb,wide8);
    *sum+=d*d;
}

// Expand both inputs at block granularity, preserving the float32
// multiplication by the E8M0 scale before widening to double.
INLINE double mxDistance(const uint8_t *x,const uint8_t *sx,const uint8_t *y,const uint8_t *sy,long groups,int w) {
    wide8 sum=0;
    for (long i=0;i<groups;i+=4) {
        float sa=scale(sx[i/4]),sb=scale(sy[i/4]);
        if (w==4) {
            floats8 a,b,c,d,u,v,z,t;
            expandBlock4(x+i*4,&a,&b,&c,&d);
            expandBlock4(y+i*4,&u,&v,&z,&t);
            addDistance(&sum,a,sa,u,sb);
            addDistance(&sum,b,sa,v,sb);
            addDistance(&sum,c,sa,z,sb);
            addDistance(&sum,d,sa,t,sb);
        } else {
            for (int j=0;j<32;j+=16) {
                halves16 a=expand8x16(x+i*8+j),b=expand8x16(y+i*8+j);
                addDistance(&sum,__builtin_convertvector(a.lo,floats8)*256,sa,
                                 __builtin_convertvector(b.lo,floats8)*256,sb);
                addDistance(&sum,__builtin_convertvector(a.hi,floats8)*256,sa,
                                 __builtin_convertvector(b.hi,floats8)*256,sb);
            }
        }
    }
    return totalWide(&sum);
}

// gocc: compactDistanceSIMD(x unsafe.Pointer, sx unsafe.Pointer, y unsafe.Pointer, sy unsafe.Pointer, groups int, w int) float64
double compactDistanceSIMD(const uint8_t *x,const uint8_t *sx,const uint8_t *y,const uint8_t *sy,long groups,long w) {
    if (!sx) return packedDistance(x,y,groups);
    if (w==4) return mxDistance(x,sx,y,sy,groups,4);
    return mxDistance(x,sx,y,sy,groups,8);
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

// Combine the inverse norm and scale before converting to float32.
// gocc: compactNormalizeSIMD(dst unsafe.Pointer, data unsafe.Pointer, scales unsafe.Pointer, groups int, w int, inv float64)
void compactNormalizeSIMD(float *dst,const uint8_t *data,const uint8_t *scales,long groups,long w,double inv) {
    for (long i=0;i<groups;i++) {
        double factor=scales ? inv*scale(scales[i/4]) : inv;
        wide8 v=__builtin_convertvector(elements(data+i*w,w),wide8)*factor;
        floats8 out=__builtin_convertvector(v,floats8);
        __builtin_memcpy(dst+8*i,&out,32);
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
        int bias=w==4 ? 128 : 119;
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

// Match Go's explicit float32 rounding of the product, including overflow.
INLINE void addScaled(float *dst,floats8 v,float alpha) {
    #pragma clang fp contract(off)
    floats8 result=read8(dst)+v*alpha;
    __builtin_memcpy(dst,&result,sizeof(result));
}

INLINE void axpyLoop(float *dst,const uint8_t *x,const uint8_t *scales,long n,int w,float alpha) {
    long i=0;
    for (;i+32<=n;i+=32) {
        floats8 a,b,c,d;
        if (w==4) {
            expandBlock4(x+i/2,&a,&b,&c,&d);
        } else {
            halves16 lo=expand8x16(x+i),hi=expand8x16(x+i+16);
            a=__builtin_convertvector(lo.lo,floats8)*256;
            b=__builtin_convertvector(lo.hi,floats8)*256;
            c=__builtin_convertvector(hi.lo,floats8)*256;
            d=__builtin_convertvector(hi.hi,floats8)*256;
        }
        // Apply the MX scale before alpha to reproduce At(i), even for
        // scales that overflow or underflow when combined with alpha.
        if (scales) {
            float s=scale(scales[i/32]);
            a*=s; b*=s; c*=s; d*=s;
        }
        addScaled(dst+i,a,alpha);
        addScaled(dst+i+8,b,alpha);
        addScaled(dst+i+16,c,alpha);
        addScaled(dst+i+24,d,alpha);
    }
    // Only unscaled vectors can have a partial block.
    for (;i<n;i+=8) addScaled(dst+i,elements(x+i*w/8,w),alpha);
}

// gocc: axpySIMD(dst unsafe.Pointer, x unsafe.Pointer, scales unsafe.Pointer, n int, w int, alpha float32)
void axpySIMD(float *dst,const uint8_t *x,const uint8_t *scales,long n,long w,float alpha) {
    if (w==16) {
        for (long i=0;i<n;i+=8) {
            half8 h;
            __builtin_memcpy(&h,x+2*i,sizeof(h));
            addScaled(dst+i,__builtin_convertvector(h,floats8),alpha);
        }
    } else if (w==8) axpyLoop(dst,x,scales,n,8,alpha);
    else axpyLoop(dst,x,scales,n,4,alpha);
}

// gocc: packedBatchSIMD(out unsafe.Pointer, rows unsafe.Pointer, query unsafe.Pointer, n int)
void packedBatchSIMD(float *out,const uint8_t **rows,const float *query,long n) {
    floats8 lo[4]={0},hi[4]={0};
    for (long i=0;i<n;i+=32) {
        floats8 u=read8(query+i),v=read8(query+i+8);
        floats8 s=read8(query+i+16),t=read8(query+i+24);
        #pragma clang loop unroll(full)
        for (int j=0;j<4;j++) {
            floats8 a,b,c,d;
            expandBlock4(rows[j]+i/2,&a,&b,&c,&d);
            lo[j]+=a*u;
            hi[j]+=b*v;
            lo[j]+=c*s;
            hi[j]+=d*t;
        }
    }
    for (int j=0;j<4;j++) out[j]=total8(lo[j]+hi[j]);
}

INLINE int sumShorts(shorts v) {
    return __builtin_reduce_add(__builtin_convertvector(v.lo,lanes)
                               +__builtin_convertvector(v.hi,lanes));
}

// Accumulate exact quarter-units in bounded chunks as in packedDot.
// gocc: packedCosineSIMD(out unsafe.Pointer, x unsafe.Pointer, y unsafe.Pointer, n int)
void packedCosineSIMD(double *out,const uint8_t *x,const uint8_t *y,long n) {
    int64_t xy=0,xx=0,yy=0;
    for (long start=0;start<n;start+=2048) {
        long end=start+2048<n ? start+2048 : n;
        shorts cross=0,left=0,right=0;
        for (long i=start;i<end;i+=32) {
            bytes16 a,b;
            __builtin_memcpy(&a,x+i/2,16);
            __builtin_memcpy(&b,y+i/2,16);
            shorts u=wideUnits(a&15),v=wideUnits(b&15);
            shorts s=wideUnits(a>>4),t=wideUnits(b>>4);
            cross+=u*v+s*t;
            left+=u*u+s*s;
            right+=v*v+t*t;
        }
        xy+=sumShorts(cross);
        xx+=sumShorts(left);
        yy+=sumShorts(right);
    }
    out[0]=xy*0.25;
    out[1]=xx*0.25;
    out[2]=yy*0.25;
}

// gocc: mxBatchSIMD(out unsafe.Pointer, rows unsafe.Pointer, scales unsafe.Pointer, query unsafe.Pointer, blocks int, w int)
void mxBatchSIMD(float *out,const uint8_t **rows,const uint8_t **scales,const float *query,long blocks,long w) {
    if (w==4) scoreMixed(out,rows,scales,query,blocks,4);
    else scoreMixed(out,rows,scales,query,blocks,8);
}

// Compare binary16 magnitudes to the seven exact E2M1 midpoints.
// Each true lane is -1. Alternating > and >= rounds ties to even.
INLINE void halfToPacked(uint8_t *dst,const uint8_t *src,long blocks) {
    for (long i=0;i<blocks*32;i+=16) {
        shorts bits;
        __builtin_memcpy(&bits,src+2*i,32);
        shorts a=bits&0x7fff;
        shorts code=-((a>0x3400)+(a>=0x3a00)+(a>0x3d00)+(a>=0x3f00)
                     +(a>0x4100)+(a>=0x4300)+(a>0x4500));
        // Infinity saturates. NaNs map to a zero with the original sign.
        code=(code&(a<=0x7c00))|((bits>>12)&8);
        bytes16 q=__builtin_convertvector(code,bytes16);
        bytes8 packed=q.even|(q.odd<<4);
        __builtin_memcpy(dst+i/2,&packed,8);
    }
}

// A single float32 block keeps MX scale selection and rounding identical
// to Decode followed by Encode. Nil scale arrays denote unscaled storage.
// gocc: convertSIMD(dst unsafe.Pointer, ds unsafe.Pointer, src unsafe.Pointer, ss unsafe.Pointer, blocks int, widths int)
void convertSIMD(uint8_t *dst,uint8_t *ds,const uint8_t *src,const uint8_t *ss,long blocks,long widths) {
    if (widths==((4<<8)|16) && !ds) {
        halfToPacked(dst,src,blocks);
        return;
    }
    int dw=widths>>8, sw=widths&255;
    for (long b=0;b<blocks;b++,src+=4*sw,dst+=4*dw) {
        float v[32];
        if (ss) {
            dequantize(v,src,ss+b,1,sw);
        } else {
            for (int i=0;i<4;i++) {
                floats8 a;
                if (sw==16) {
                    half8 h;
                    __builtin_memcpy(&h,src+16*i,16);
                    a=__builtin_convertvector(h,floats8);
                } else a=elements(src+i*sw,sw);
                __builtin_memcpy(v+8*i,&a,32);
            }
        }
        if (ds) quantize(dst,ds+b,v,1,dw);
        else if (dw==4) {
            for (int i=0;i<4;i++) {
                bytes8 codes;
                narrow((uint8_t*)&codes,v+8*i,8,4,1,126,7,0,0x1p22f);
                __auto_type packed=codes.even|(codes.odd<<4);
                __builtin_memcpy(dst+4*i,&packed,4);
            }
        } else if (dw==8) narrow(dst,v,32,8,3,120,126,127,0x1p14f);
        else {
            for (int i=0;i<4;i++) {
                half8 h=__builtin_convertvector(read8(v+8*i),half8);
                __builtin_memcpy(dst+16*i,&h,16);
            }
        }
    }
}

// gocc: dotNormSIMD(out unsafe.Pointer, x unsafe.Pointer, sx unsafe.Pointer, y unsafe.Pointer, blocks int, w int)
void dotNormSIMD(double *out,const uint8_t *x,const uint8_t *sx,const float *y,long blocks,long w) {
    search(out,x,sx,y,blocks,w,0);
}

// gocc: cosine32SIMD(out unsafe.Pointer, x unsafe.Pointer, sx unsafe.Pointer, y unsafe.Pointer, blocks int, w int)
void cosine32SIMD(double *out,const uint8_t *x,const uint8_t *sx,const float *y,long blocks,long w) {
    search(out,x,sx,y,blocks,w,1);
}
