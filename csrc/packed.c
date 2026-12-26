// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

#include "search.h"
#include "narrow.h"
#include "expand.h"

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

INLINE lanes rounded(floats8 x) {
    return narrowLanes((lanes)x,4,1,126,7,0,0x1p22f);
}

INLINE void storeBlock(uint8_t *dst,lanes a,lanes b,lanes c,lanes d) {
#ifdef __aarch64__
    bytes32 codes;
    codes.lo.lo=__builtin_convertvector(a,bytes8);
    codes.lo.hi=__builtin_convertvector(b,bytes8);
    codes.hi.lo=__builtin_convertvector(c,bytes8);
    codes.hi.hi=__builtin_convertvector(d,bytes8);
    bytes16 packed=codes.even|(codes.odd<<4);
    __builtin_memcpy(dst,&packed,16);
#else
    // Pack lane-wise, then restore the input order across the AVX2 halves.
    a&=255; b&=255; c&=255; d&=255;
    __m256i ab=_mm256_packs_epi32((__m256i)a,(__m256i)b);
    __m256i cd=_mm256_packs_epi32((__m256i)c,(__m256i)d);
    __m256i codes=_mm256_packus_epi16(ab,cd);
    codes=_mm256_permutevar8x32_epi32(codes,_mm256_setr_epi32(0,4,1,5,2,6,3,7));
    // Multiply each adjacent pair by [1,16] and add into one byte.
    __m256i pairs=_mm256_maddubs_epi16(codes,_mm256_set1_epi16(0x1001));
    __m128i packed=_mm_packus_epi16(_mm256_castsi256_si128(pairs),_mm256_extracti128_si256(pairs,1));
    _mm_storeu_si128((__m128i*)dst,packed);
#endif
}

INLINE void encodeBlock(uint8_t *dst,const float *src) {
    lanes a=rounded(read8(src));
    lanes b=rounded(read8(src+8));
    lanes c=rounded(read8(src+16));
    lanes d=rounded(read8(src+24));
    storeBlock(dst,a,b,c,d);
}

INLINE void decodeBlock4(float *dst,const uint8_t *x) {
    floats8 a,b,c,d;
    expandBlock4(x,&a,&b,&c,&d);
    __builtin_memcpy(dst,&a,32);
    __builtin_memcpy(dst+8,&b,32);
    __builtin_memcpy(dst+16,&c,32);
    __builtin_memcpy(dst+24,&d,32);
}

// gocc: packedEncodeSIMD(dst unsafe.Pointer, src unsafe.Pointer, n int)
void packedEncodeSIMD(uint8_t *dst, const float *src, long n) {
    long i=0;
    for (; i+32<=n; i+=32) encodeBlock(dst+i/2,src+i);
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
    for (; i+32<=n; i+=32) decodeBlock4(dst+i,src+i/2);
    for (; i<n; i+=8) {
        floats8 v = elements(src+i/2,4);
        __builtin_memcpy(dst+i, &v, sizeof(v));
    }
}

// gocc: compactSumSIMD(x unsafe.Pointer, groups int) float64
double compactSumSIMD(const uint8_t *x, long groups) {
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

// gocc: compactDistanceSIMD(x unsafe.Pointer, y unsafe.Pointer, groups int) float64
double compactDistanceSIMD(const uint8_t *x,const uint8_t *y,long groups) {
    return packedDistance(x,y,groups);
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

// gocc: compactMinMaxSIMD(out unsafe.Pointer, x unsafe.Pointer, groups int)
void compactMinMaxSIMD(float *out,const uint8_t *x,long groups) {
    if (groups>=4) {
        packedMinMax(out,x,groups);
        return;
    }
    lanes lo = 0x7fffffff, hi = -2147483647-1;
    for (long i=0;i<groups;i++) {
        lanes bits = (lanes)elements(x+i*4,4);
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

// gocc: compactNormalizeSIMD(dst unsafe.Pointer, data unsafe.Pointer, groups int, inv float64)
void compactNormalizeSIMD(float *dst,const uint8_t *data,long groups,double inv) {
    for (long i=0;i<groups;i++) {
        wide8 v=__builtin_convertvector(elements(data+i*4,4),wide8)*inv;
        floats8 out=__builtin_convertvector(v,floats8);
        __builtin_memcpy(dst+8*i,&out,32);
    }
}

INLINE void addScaled(float *dst,floats8 v,float alpha) {
    #pragma clang fp contract(off)
    floats8 result=read8(dst)+v*alpha;
    __builtin_memcpy(dst,&result,sizeof(result));
}

INLINE void axpyLoop(float *dst,const uint8_t *x,long n,int w,float alpha) {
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
        addScaled(dst+i,a,alpha);
        addScaled(dst+i+8,b,alpha);
        addScaled(dst+i+16,c,alpha);
        addScaled(dst+i+24,d,alpha);
    }
    for (;i<n;i+=8) addScaled(dst+i,elements(x+i*w/8,w),alpha);
}

// gocc: axpySIMD(dst unsafe.Pointer, x unsafe.Pointer, n int, w int, alpha float32)
void axpySIMD(float *dst,const uint8_t *x,long n,long w,float alpha) {
    if (w==16) {
        for (long i=0;i<n;i+=8) {
            half8 h;
            __builtin_memcpy(&h,x+2*i,sizeof(h));
            addScaled(dst+i,__builtin_convertvector(h,floats8),alpha);
        }
    } else if (w==8) axpyLoop(dst,x,n,8,alpha);
    else axpyLoop(dst,x,n,4,alpha);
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

// gocc: convertSIMD(dst unsafe.Pointer, src unsafe.Pointer, blocks int, widths int)
void convertSIMD(uint8_t *dst,const uint8_t *src,long blocks,long widths) {
    if (widths==((4<<8)|16)) {
        halfToPacked(dst,src,blocks);
        return;
    }
    int dw=widths>>8, sw=widths&255;
    for (long b=0;b<blocks;b++,src+=4*sw,dst+=4*dw) {
        float v[32];
        for (int i=0;i<4;i++) {
            floats8 a;
            if (sw==16) {
                half8 h;
                __builtin_memcpy(&h,src+16*i,16);
                a=__builtin_convertvector(h,floats8);
            } else a=elements(src+i*sw,sw);
            __builtin_memcpy(v+8*i,&a,32);
        }
        if (dw==4) {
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

INLINE void search(double *out,const uint8_t *x,
                   const float *y,long blocks,long w,int cosine) {
    if (w==4) searchLoop(out,x,y,blocks,4,cosine);
    else if (w==8) searchLoop(out,x,y,blocks,8,cosine);
    else searchLoop(out,x,y,blocks,16,cosine);
}

// gocc: dotNormSIMD(out unsafe.Pointer, x unsafe.Pointer, y unsafe.Pointer, blocks int, w int)
void dotNormSIMD(double *out,const uint8_t *x,const float *y,long blocks,long w) {
    search(out,x,y,blocks,w,0);
}

// gocc: cosine32SIMD(out unsafe.Pointer, x unsafe.Pointer, y unsafe.Pointer, blocks int, w int)
void cosine32SIMD(double *out,const uint8_t *x,const float *y,long blocks,long w) {
    search(out,x,y,blocks,w,1);
}
