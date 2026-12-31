// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

#include "search.h"
#include "single.h"

// gocc: Reduce32Wide(out unsafe.Pointer, x unsafe.Pointer, y unsafe.Pointer, n int, op int)
void Reduce32Wide(double *out,const float *x,const float *y,long n,long op) {
    dispatch32(out,x,y,n,op);
}

INLINE int block4(const uint8_t *x, const uint8_t *y) {
    // VPMADDWD sums adjacent products directly into 32-bit lanes.
    bytes16 a,b;
    __builtin_memcpy(&a,x,16);
    __builtin_memcpy(&b,y,16);
    lanes lo = (lanes)_mm256_madd_epi16((__m256i)wideUnits(a&15),(__m256i)wideUnits(b&15));
    lanes hi = (lanes)_mm256_madd_epi16((__m256i)wideUnits(a>>4),(__m256i)wideUnits(b>>4));
    return __builtin_reduce_add(lo+hi);
}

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

// gocc: PackedDotProd(x unsafe.Pointer, y unsafe.Pointer, n int) float64
double PackedDotProd(const uint8_t *x,const uint8_t *y,long n) {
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

INLINE __m512 expand16(__m128i x) {
    __m128i codes=_mm_unpacklo_epi8(x,_mm_srli_epi16(x,4));
    // VPERMPS reads only the low four index bits. The table contains
    // every E2M1 bit pattern, including both signed zeros.
    __m512 table=_mm512_setr_ps(0,.5,1,1.5,2,3,4,6,-0.0,-.5,-1,-1.5,-2,-3,-4,-6);
    return _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(codes),table);
}

// gocc: PackedDot32Wide(x unsafe.Pointer, y unsafe.Pointer, n int) float32
float PackedDot32Wide(const uint8_t *x,const float *y,long n) {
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

// Four independent rows share every query load. The caller supplies
// complete blocks and handles any remaining rows separately.
// gocc: PackedBatchWide(out unsafe.Pointer, rows unsafe.Pointer, query unsafe.Pointer, n int)
void PackedBatchWide(float *out,const uint8_t **rows,const float *query,long n) {
    #pragma clang fp contract(off)
    __m512 a=_mm512_setzero_ps(),b=a,c=a,d=a;
    for (long i=0;i<n;i+=16) {
        __m512 q=_mm512_loadu_ps(query+i);
        a+=q*expand16(_mm_loadl_epi64((const __m128i *)(rows[0]+i/2)));
        b+=q*expand16(_mm_loadl_epi64((const __m128i *)(rows[1]+i/2)));
        c+=q*expand16(_mm_loadl_epi64((const __m128i *)(rows[2]+i/2)));
        d+=q*expand16(_mm_loadl_epi64((const __m128i *)(rows[3]+i/2)));
    }
    out[0]=_mm512_reduce_add_ps(a);
    out[1]=_mm512_reduce_add_ps(b);
    out[2]=_mm512_reduce_add_ps(c);
    out[3]=_mm512_reduce_add_ps(d);
}

// Accumulate three products from the same magnitudes. Transfer the
// left sign to the right nibble only for the cross product.
INLINE void cosineBytes(__m512i x,__m512i y,__m512i *xy,__m512i *xx,__m512i *yy) {
    __m512i mag=_mm512_broadcast_i32x4((__m128i)magnitudes);
    __m512i val=_mm512_broadcast_i32x4((__m128i)signedUnits);
    __m512i a=_mm512_shuffle_epi8(mag,x),b=_mm512_shuffle_epi8(mag,y);
    __m512i signedB=_mm512_shuffle_epi8(val,y^(x&_mm512_set1_epi8(8)));
    *xy=_mm512_dpbusd_epi32(*xy,a,signedB);
    *xx=_mm512_dpbusd_epi32(*xx,a,a);
    *yy=_mm512_dpbusd_epi32(*yy,b,b);
}

// gocc: PackedCosineWide(out unsafe.Pointer, x unsafe.Pointer, y unsafe.Pointer, n int)
void PackedCosineWide(double *out,const uint8_t *x,const uint8_t *y,long n) {
    __m512i mask=_mm512_set1_epi8(15);
    __m512i xy=_mm512_setzero_si512(),xx=xy,yy=xy;
    for (long i=0;i<n;i+=128) {
        __m512i a=_mm512_loadu_si512(x+i/2),b=_mm512_loadu_si512(y+i/2);
        cosineBytes(a&mask,b&mask,&xy,&xx,&yy);
        cosineBytes(_mm512_srli_epi16(a,4)&mask,_mm512_srli_epi16(b,4)&mask,&xy,&xx,&yy);
    }
    // The caller caps each reduction at 2^23 elements.
    out[0]=_mm512_reduce_add_epi32(xy)*0.25;
    out[1]=_mm512_reduce_add_epi32(xx)*0.25;
    out[2]=_mm512_reduce_add_epi32(yy)*0.25;
}

// Expand E4M3FN at 1/256 scale. Track NaNs once per reduction instead
// of forming a binary16 NaN for every occurrence in the hot loop.
INLINE __m512 widen8(__m128i raw,__m128i *peak) {
    *peak=_mm_max_epu8(*peak, _mm_and_si128(raw,_mm_set1_epi8(127)));
    __m256i v=_mm256_cvtepi8_epi16(raw);
    return _mm512_cvtph_ps(_mm256_and_si256(_mm256_slli_epi16(v,7),_mm256_set1_epi16(0xbfff)));
}

INLINE __m512 expandFlat(const uint8_t *p,int w,int tail,__m128i *peak) {
    if (w==8) {
        __m128i raw=tail ? _mm_loadl_epi64((const __m128i*)p) : _mm_loadu_si128((const __m128i*)p);
        return widen8(raw,peak);
    }
    __m256i raw=tail ? _mm256_zextsi128_si256(_mm_loadu_si128((const __m128i*)p))
                     : _mm256_loadu_si256((const __m256i*)p);
    return _mm512_cvtph_ps(raw);
}

INLINE __m512 flatProduct(__m512 acc,const uint8_t *x,const uint8_t *y,int w,int query,int tail,__m128i *peak) {
    #pragma clang fp contract(off)
    __m512 a=expandFlat(x,w,tail,peak);
    if (query) {
        // Restore the full E4M3FN exponent before multiplying to avoid
        // underflow on subnormal queries.
        __m512 b=tail ? _mm512_maskz_loadu_ps(0xff,y) : _mm512_loadu_ps(y);
        return acc+(w==8 ? a*256 : a)*b;
    }
    // Both formats have short significands, so every finite
    // product is exact in float32, so fusion keeps its value.
    return _mm512_fmadd_ps(a,expandFlat(y,w,tail,peak),acc);
}

// Match the AVX2 horizontal order to keep cancellation and overflow
// behavior unchanged for float32 queries.
INLINE float reduceFlat(__m512 sum) {
    __m256 v=_mm256_add_ps(_mm512_castps512_ps256(sum),
                          _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(sum),1)));
    __m128 s=_mm_add_ps(_mm256_castps256_ps128(v),_mm256_extractf128_ps(v,1));
    s=_mm_hadd_ps(s,s);
    return _mm_cvtss_f32(_mm_hadd_ps(s,s));
}

INLINE float flatDot(const uint8_t *x,const uint8_t *y,long n,int w,int query) {
    __m128i peak=_mm_setzero_si128();
    __m512 sum=_mm512_setzero_ps();
    long stride=query ? 4 : w/8;
    long i=0;
    // Independent sums for encoded vectors. Keep the mixed path at
    // 16 lanes to match the AVX2 order for full-range float32 inputs.
    if (!query) {
        __m512 hi=sum;
        for (;i+32<=n;i+=32) {
            sum=flatProduct(sum,x+i*(w/8),y+i*stride,w,0,0,&peak);
            hi=flatProduct(hi,x+(i+16)*(w/8),y+(i+16)*stride,w,0,0,&peak);
        }
        sum+=hi;
    }
    for (;i+16<=n;i+=16)
        sum=flatProduct(sum,x+i*(w/8),y+i*stride,w,query,0,&peak);
    // Go dispatches multiples of eight. Load only the remaining half-vector.
    if (i<n) sum=flatProduct(sum,x+i*(w/8),y+i*stride,w,query,1,&peak);
    if (_mm_movemask_epi8(_mm_cmpeq_epi8(peak,_mm_set1_epi8(127)))) return asFloat(0x7fc00000);
    float v=reduceFlat(sum);
    return w==8 && !query ? v*65536 : v;
}

// gocc: FlatDotWide(x unsafe.Pointer, y unsafe.Pointer, n int, w int, query int) float32
float FlatDotWide(const uint8_t *x,const uint8_t *y,long n,long w,long query) {
    if (w==8) {
        if (query) return flatDot(x,y,n,8,1);
        return flatDot(x,y,n,8,0);
    }
    if (query) return flatDot(x,y,n,16,1);
    return flatDot(x,y,n,16,0);
}

INLINE void batch512(float *out,const uint8_t **rows,const float *query,long n,int w) {
    __m512 sums[4]={0};
    __m128i peak[4]={0};
    for (long i=0;i<n;i+=16) {
        #pragma clang loop unroll(full)
        for (int j=0;j<4;j++)
            sums[j]=flatProduct(sums[j],rows[j]+i*(w/8),(const uint8_t*)(query+i),w,1,0,&peak[j]);
    }
    for (int j=0;j<4;j++) {
        float v=reduceFlat(sums[j]);
        if (_mm_movemask_epi8(_mm_cmpeq_epi8(peak[j],_mm_set1_epi8(127)))) v=asFloat(0x7fc00000);
        out[j]=v;
    }
}

// gocc: FlatBatchWide(out unsafe.Pointer, rows unsafe.Pointer, query unsafe.Pointer, n int, w int)
void FlatBatchWide(float *out,const uint8_t **rows,const float *query,long n,long w) {
    if (w==8) batch512(out,rows,query,n,8);
    else batch512(out,rows,query,n,16);
}

// Keep ordinary queries in 16 float32 lanes. Route extreme exponents
// through the wide path before multiplying so tiny queries don't disappear
// and large ones cannot overflow. Exact zeros are common in sparse queries.
INLINE __mmask16 needsWide(__m512 q) {
    __m512i bits=_mm512_and_si512(_mm512_castps_si512(q),_mm512_set1_epi32(0x7fffffff));
    // Nonzero |q| in [2^-60,2^30] keeps q*q normal even at the low
    // endpoint and its sum finite for any Go slice length.
    __m512i lo=_mm512_set1_epi32((127-60)<<23);
    return _mm512_mask_cmpgt_epu32_mask(_mm512_test_epi32_mask(bits,bits),
            _mm512_sub_epi32(bits,lo),_mm512_set1_epi32(90<<23));
}

// DotNorm uses integer units, so only large queries need widening.
// Discard the sign and test for a magnitude of at least 2^24.
INLINE __mmask16 hugeQuery(__m512 q) {
    __m512i bits=_mm512_castps_si512(q);
    return _mm512_cmpge_epu32_mask(_mm512_add_epi32(bits,bits),_mm512_set1_epi32((uint32_t)(127+24)<<24));
}

// Expand both halves of a packed block with one load and shift.
INLINE void unpack32(const uint8_t *x,__m512 *a,__m512 *b) {
    __m128i bytes=_mm_loadu_si128((const __m128i*)x);
    __m128i high=_mm_srli_epi16(bytes,4);
    __m512 units=_mm512_setr_ps(0,1,2,3,4,6,8,12,-0.,-1,-2,-3,-4,-6,-8,-12);
    *a=_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_unpacklo_epi8(bytes,high)),units);
    *b=_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_unpackhi_epi8(bytes,high)),units);
}

// Modes 0 and 1 compute DotNorm and cosine respectively.
enum { PreparedHalf=2 };
INLINE void flatSearch(double *out,const uint8_t *x,const float *y,long blocks,int w,int mode) {
    __m128i peak=_mm_setzero_si128();
    // Multiply in whole units to retain tiny query components. A prepared
    // batch has already checked the query range and can skip this step.
    float boost=1;
    if (w==16 && mode!=PreparedHalf) boost=0x1p24f;
    if (w==8 && mode==0) boost=0x1p17f;
    const uint8_t *start=x;
    const float *query=y;
    long count=blocks;
    __m512 xx[2]={0},xy[2]={0},yy[2]={0};
    for (;blocks>0;blocks--,x+=4*w,y+=32) {
        __m512 q[2]={_mm512_loadu_ps(y),_mm512_loadu_ps(y+16)};
        __m512 v[2];
        if (mode==0) {
            if (hugeQuery(q[0])|hugeQuery(q[1])) break;
        } else if (w!=16 && (needsWide(q[0])|needsWide(q[1]))) break;
        if (w==4) unpack32(x,&v[0],&v[1]);
        #pragma clang loop unroll(full)
        for (int j=0;j<2;j++) {
            __m512 a=w==4 ? v[j] : expandFlat(x+j*w*2,w,0,&peak);
            xx[j]=_mm512_fmadd_ps(a,a,xx[j]);
            xy[j]=_mm512_fmadd_ps(a*boost,q[j],xy[j]);
            if (mode==1) yy[j]=_mm512_fmadd_ps(q[j],q[j],yy[j]);
        }
    }
    double unit=w==4 ? 0.5 : (w==8 ? 256 : 1);
    if (_mm_movemask_epi8(_mm_cmpeq_epi8(peak,_mm_set1_epi8(127)))) unit=asFloat(0x7fc00000);
    out[0]=_mm512_reduce_add_ps(xy[0]+xy[1])*(unit/boost);
    out[1]=_mm512_reduce_add_ps(xx[0]+xx[1])*unit*unit;
    out[2]=_mm512_reduce_add_ps(yy[0]+yy[1]);
    // For FP16 the squared query norm bounds every component. Check it
    // once after the loop. Recompute in double if squaring could lose
    // significant tiny terms, or the boosted dot could overflow.
    if (w==16 && mode==1) {
        if (!(out[2]>=0x1p-30 && out[2]<=0x1p60))
            searchLoop(out,start,query,count,16,1);
    }
    if (blocks) {
        double tail[3];
        searchLoop(tail,x,y,blocks,w,mode);
        for (int i=0;i<3;i++) out[i]+=tail[i];
    }
}

INLINE void wideSearch(double *out,const uint8_t *x,const float *y,long blocks,long w,int cosine) {
    if (w==4) flatSearch(out,x,y,blocks,4,cosine);
    else if (w==8) flatSearch(out,x,y,blocks,8,cosine);
    else flatSearch(out,x,y,blocks,16,cosine);
}

// gocc: DotNormWide(out unsafe.Pointer, x unsafe.Pointer, y unsafe.Pointer, blocks int, w int)
void DotNormWide(double *out,const uint8_t *x,const float *y,long blocks,long w) {
    wideSearch(out,x,y,blocks,w,0);
}

// gocc: Cosine32Wide(out unsafe.Pointer, x unsafe.Pointer, y unsafe.Pointer, blocks int, w int)
void Cosine32Wide(double *out,const uint8_t *x,const float *y,long blocks,long w) {
    wideSearch(out,x,y,blocks,w,1);
}

// gocc: Encode16Wide(dst unsafe.Pointer, src unsafe.Pointer, n int)
void Encode16Wide(uint16_t *dst,const float *src,long n) {
    long i=0;
    #pragma clang loop unroll_count(4)
    for (;i+16<=n;i+=16)
        _mm256_storeu_si256((__m256i*)(dst+i),_mm512_cvtps_ph(_mm512_loadu_ps(src+i),0));
    if (i<n) {
        unsigned mask=(1u<<(n-i))-1;
        __m256i tail=_mm512_cvtps_ph(_mm512_maskz_loadu_ps(mask,src+i),0);
        _mm512_mask_storeu_epi16(dst+i,mask,_mm512_castsi256_si512(tail));
    }
}

typedef struct {const uint8_t *data; long len,cap;} halfRow;

// gocc: CosineBatch16(out unsafe.Pointer, rows unsafe.Pointer, q unsafe.Pointer, count int, inv float64) int
long CosineBatch16(float *out,const void *data,const float *q,long count,double inv) {
    const halfRow *rows=data;
    long n=rows[0].len,blocks=n/32;
    // Return before writing so Go can use the full-range path.
    for (long j=0;j<blocks*32;j+=16)
        if (needsWide(_mm512_loadu_ps(q+j))) return 0;
    for (long i=0;i<count;i++) {
        if (i+1<count && rows[i+1].data!=rows[i].data+2*n) {
            for (long j=0;j<2*n;j+=64)
                __builtin_prefetch(rows[i+1].data+j,0,2);
        }
        double sums[3];
        flatSearch(sums,rows[i].data,q,blocks,16,PreparedHalf);
        // The incomplete block uses double precision, just like the
        // scalar tail. Masked loads never touch the next borrowed row.
        if (n%32) {
            __m512d xy=_mm512_setzero_pd(),xx=xy;
            for (long j=blocks*32;j<n;j+=8) {
                unsigned mask=((1u<<(n-j))-1)&255;
                __m128i h=_mm512_castsi512_si128(_mm512_maskz_loadu_epi16(mask,rows[i].data+j*2));
                __m512d a=_mm512_cvtps_pd(_mm256_cvtph_ps(h));
                __m512d b=_mm512_cvtps_pd(_mm512_castps512_ps256(_mm512_maskz_loadu_ps(mask,q+j)));
                xy=_mm512_fmadd_pd(a,b,xy);
                xx=_mm512_fmadd_pd(a,a,xx);
            }
            sums[0]+=_mm512_reduce_add_pd(xy);
            sums[1]+=_mm512_reduce_add_pd(xx);
        }
        double v=sums[0]*inv/__builtin_sqrt(sums[1]);
        out[i]=v>1?1:(v< -1?-1:v);
    }
    return 1;
}

#define NARROW_WIDE
#include "narrow.h"

INLINE __m128i codes16(const float *src,int w) {
    narrowInts bits;
    __builtin_memcpy(&bits,src,sizeof(bits));
    narrowInts v=w==4 ? narrowLanes(bits,4,1,126,7,0,0x1p22f)
                      : narrowLanes(bits,8,3,120,126,127,0x1p14f);
    return _mm512_cvtepi32_epi8((__m512i)v);
}

// gocc: Encode8Wide(dst unsafe.Pointer, src unsafe.Pointer, n int)
void Encode8Wide(uint8_t *dst,const float *src,long n) {
    for (long i=0;i<n;i+=16)
        _mm_storeu_si128((__m128i*)(dst+i),codes16(src+i,8));
}

// gocc: Encode4Wide(dst unsafe.Pointer, src unsafe.Pointer, n int)
void Encode4Wide(uint8_t *dst,const float *src,long n) {
    const __m128i weights=_mm_set1_epi16(0x1001);
    for (long i=0;i<n;i+=32) {
        __m128i a=_mm_maddubs_epi16(codes16(src+i,4),weights);
        __m128i b=_mm_maddubs_epi16(codes16(src+i+16,4),weights);
        _mm_storeu_si128((__m128i*)(dst+i/2),_mm_packus_epi16(a,b));
    }
}
