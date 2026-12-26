#include "search.h"
#include "expand.h"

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

// Four independent rows share every query load. The caller supplies
// complete blocks and handles any remaining rows separately.
// gocc: packedBatchWide(out unsafe.Pointer, rows unsafe.Pointer, query unsafe.Pointer, n int)
void packedBatchWide(float *out,const uint8_t **rows,const float *query,long n) {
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

// gocc: packedCosineWide(out unsafe.Pointer, x unsafe.Pointer, y unsafe.Pointer, n int)
void packedCosineWide(double *out,const uint8_t *x,const uint8_t *y,long n) {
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

// gocc: flatDotWide(x unsafe.Pointer, y unsafe.Pointer, n int, w int, query int) float32
float flatDotWide(const uint8_t *x,const uint8_t *y,long n,long w,long query) {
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

// gocc: flatBatchWide(out unsafe.Pointer, rows unsafe.Pointer, query unsafe.Pointer, n int, w int)
void flatBatchWide(float *out,const uint8_t **rows,const float *query,long n,long w) {
    if (w==8) batch512(out,rows,query,n,8);
    else batch512(out,rows,query,n,16);
}

// gocc: mxBatchWide(out unsafe.Pointer, rows unsafe.Pointer, scales unsafe.Pointer, query unsafe.Pointer, blocks int, w int)
void mxBatchWide(float *out,const uint8_t **rows,const uint8_t **scales,const float *query,long blocks,long w) {
    if (w==4) scoreMixed(out,rows,scales,query,blocks,4);
    else scoreMixed(out,rows,scales,query,blocks,8);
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

// DotNorm32 uses integer units, so only large queries need widening.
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

INLINE void flatSearch(double *out,const uint8_t *x,const float *y,long blocks,int w,int cosine) {
    __m128i peak=_mm_setzero_si128();
    // The smallest binary16 is 2^-24. E4M3FN is expanded at 1/256
    // scale, so its smallest lane is 2^-17. Scale only the dot input
    // to whole units to preserve subnormal queries. FP4 is already
    // in half-units. Cosine needs the full exponent guard for q*q.
    float boost=cosine || w==4 ? 1 : (w==16 ? 0x1p24f : 0x1p17f);
    __m512 xx[2]={0},xy[2]={0},yy[2]={0};
    for (;blocks>0;blocks--,x+=4*w,y+=32) {
        __m512 q[2]={_mm512_loadu_ps(y),_mm512_loadu_ps(y+16)};
        __m512 v[2];
        if (!cosine) {
            if (hugeQuery(q[0])|hugeQuery(q[1])) break;
        } else if (needsWide(q[0])|needsWide(q[1])) break;
        if (w==4) unpack32(x,&v[0],&v[1]);
        #pragma clang loop unroll(full)
        for (int j=0;j<2;j++) {
            __m512 a=w==4 ? v[j] : expandFlat(x+j*w*2,w,0,&peak);
            xx[j]=_mm512_fmadd_ps(a,a,xx[j]);
            xy[j]=_mm512_fmadd_ps(a*boost,q[j],xy[j]);
            if (cosine) yy[j]=_mm512_fmadd_ps(q[j],q[j],yy[j]);
        }
    }
    double unit=w==4 ? 0.5 : (w==8 ? 256 : 1);
    if (_mm_movemask_epi8(_mm_cmpeq_epi8(peak,_mm_set1_epi8(127)))) unit=asFloat(0x7fc00000);
    out[0]=_mm512_reduce_add_ps(xy[0]+xy[1])*(unit/boost);
    out[1]=_mm512_reduce_add_ps(xx[0]+xx[1])*unit*unit;
    out[2]=_mm512_reduce_add_ps(yy[0]+yy[1]);
    if (blocks) {
        double tail[3];
        searchLoop(tail,x,(const uint8_t*)0,y,blocks,w,cosine);
        for (int i=0;i<3;i++) out[i]+=tail[i];
    }
}

INLINE void wideSearch(double *out,const uint8_t *x,const uint8_t *sx,const float *y,long blocks,long w,int cosine) {
    if (sx) {
        if (w==4) searchLoop(out,x,sx,y,blocks,4,cosine);
        else searchLoop(out,x,sx,y,blocks,8,cosine);
    } else if (w==4) flatSearch(out,x,y,blocks,4,cosine);
    else if (w==8) flatSearch(out,x,y,blocks,8,cosine);
    else flatSearch(out,x,y,blocks,16,cosine);
}

// gocc: dotNormWide(out unsafe.Pointer, x unsafe.Pointer, sx unsafe.Pointer, y unsafe.Pointer, blocks int, w int)
void dotNormWide(double *out,const uint8_t *x,const uint8_t *sx,const float *y,long blocks,long w) {
    wideSearch(out,x,sx,y,blocks,w,0);
}

// gocc: cosine32Wide(out unsafe.Pointer, x unsafe.Pointer, sx unsafe.Pointer, y unsafe.Pointer, blocks int, w int)
void cosine32Wide(double *out,const uint8_t *x,const uint8_t *sx,const float *y,long blocks,long w) {
    wideSearch(out,x,sx,y,blocks,w,1);
}

// Convert 16 finite magnitudes at once. As in narrowLanes, add half
// an ulp minus one plus the retained low bit for ties to even. The
// low bits of the biased float sum give the rounded subnormal code.
INLINE __m128i mxCodes(__m512i raw,__m512i mag,__m512 inv,int w) {
    int shift=w==4 ? 22 : 20;
    int bias=w==4 ? 126 : 120;
    __m512 a=_mm512_mul_ps(_mm512_castsi512_ps(mag),inv);
    __m512i bits=_mm512_castps_si512(a);
    __m512i round=_mm512_srli_epi32(bits,shift)&_mm512_set1_epi32(1);
    __m512i offset=_mm512_set1_epi32((1<<(shift-1))-1-(bias<<23));
    __m512i normal=_mm512_srli_epi32(_mm512_add_epi32(_mm512_add_epi32(bits,round),offset),shift);
    normal=_mm512_min_epi32(normal,_mm512_set1_epi32(w==4 ? 7 : 126));
    __mmask16 small=_mm512_cmplt_epi32_mask(bits,_mm512_set1_epi32((bias+1)<<23));
    __m512i code=_mm512_castps_si512(_mm512_mask_add_ps(_mm512_castsi512_ps(normal),small,a,_mm512_set1_ps(w==4 ? 0x1p22f : 0x1p14f)));
    __m512i sign=_mm512_srli_epi32(raw,32-w)&_mm512_set1_epi32(1<<(w-1));
    return _mm512_cvtepi32_epi8(code|sign);
}

INLINE void quantizeWide(uint8_t *dst,uint8_t *scales,const float *src,long blocks,int w) {
    __m512i mask=_mm512_set1_epi32(0x7fffffff);
    for (long i=0;i<blocks;i++,src+=32,dst+=4*w) {
        __m512i a=_mm512_loadu_si512(src),b=_mm512_loadu_si512(src+16);
        __m512i x=a&mask,y=b&mask;
        uint32_t peak=_mm512_reduce_max_epi32(_mm512_max_epi32(x,y));
        if (peak>=0x7f800000) {
            scales[i]=255;
            __builtin_memset(dst,0,4*w);
            continue;
        }
        int e=mxExponent(peak,w);
        scales[i]=e;
        __m512 inv=_mm512_set1_ps(asFloat((uint32_t)(254-e)<<23));
        __m128i lo=mxCodes(a,x,inv,w),hi=mxCodes(b,y,inv,w);
        if (w==4) {
            __m128i weights=_mm_set1_epi16(0x1001);
            lo=_mm_maddubs_epi16(lo,weights);
            hi=_mm_maddubs_epi16(hi,weights);
            _mm_storeu_si128((__m128i*)dst,_mm_packus_epi16(lo,hi));
        } else {
            _mm_storeu_si128((__m128i*)dst,lo);
            _mm_storeu_si128((__m128i*)(dst+16),hi);
        }
    }
}

// gocc: mxQuantizeWide(dst unsafe.Pointer, scales unsafe.Pointer, src unsafe.Pointer, blocks int, w int)
void mxQuantizeWide(uint8_t *dst,uint8_t *scales,const float *src,long blocks,long w) {
    if (w==4) quantizeWide(dst,scales,src,blocks,4);
    else quantizeWide(dst,scales,src,blocks,8);
}

// Use the same scaled float32 values for Decode and DistanceSquared.
// The extra exponent offset folds the expansion factor into the scale
// except at the upper end of E8M0, where that factor would overflow.
INLINE void mxExpand(const uint8_t *x,int e,int w,__m512 *lo,__m512 *hi) {
    if (e==255) {
        *lo=*hi=_mm512_set1_ps(asFloat(0x7fc00000));
        return;
    }
    float s;
    if (w==4) {
        unpack32(x,lo,hi);
        s=e<2 ? (e==0 ? 0x1p-128f : 0x1p-127f) : asFloat((uint32_t)(e-1)<<23);
    } else {
        // Expand both halves of this E4M3FN block together. As in
        // expand8x16, the intermediate binary16 values are scaled by 1/256.
        __m512i v=_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i*)x));
        __m512i mask=_mm512_set1_epi16(127);
        __mmask32 nan=_mm512_cmpeq_epi16_mask(v&mask,mask);
        __m512i h=(_mm512_slli_epi16(v,7)&_mm512_set1_epi16(0xbfff))^_mm512_maskz_set1_epi16(nan,0x4180);
        *lo=_mm512_cvtph_ps(_mm512_castsi512_si256(h));
        *hi=_mm512_cvtph_ps(_mm512_extracti64x4_epi64(h,1));
        if (e<=246) s=asFloat((uint32_t)(e+8)<<23);
        else {
            *lo*=256;
            *hi*=256;
            s=asFloat((uint32_t)e<<23);
        }
    }
    *lo*=s;
    *hi*=s;
}

INLINE void decodeWide(float *dst,const uint8_t *x,const uint8_t *sx,long blocks,int w) {
    for (long i=0;i<blocks;i++,x+=4*w,dst+=32) {
        __m512 a,b;
        mxExpand(x,sx[i],w,&a,&b);
        _mm512_storeu_ps(dst,a);
        _mm512_storeu_ps(dst+16,b);
    }
}

// gocc: mxDecodeWide(dst unsafe.Pointer, x unsafe.Pointer, sx unsafe.Pointer, blocks int, w int)
void mxDecodeWide(float *dst,const uint8_t *x,const uint8_t *sx,long blocks,long w) {
    if (w==4) decodeWide(dst,x,sx,blocks,4);
    else decodeWide(dst,x,sx,blocks,8);
}

INLINE double distanceWide(const uint8_t *x,const uint8_t *sx,const uint8_t *y,const uint8_t *sy,long blocks,int w) {
    #pragma clang fp contract(off)
    wide8 sum=0;
    for (long i=0;i<blocks;i++,x+=4*w,y+=4*w) {
        __m512 a[2],b[2];
        mxExpand(x,sx[i],w,a,a+1);
        mxExpand(y,sy[i],w,b,b+1);
        #pragma clang loop unroll(full)
        for (int j=0;j<2;j++) {
            __m256 al=_mm512_castps512_ps256(a[j]),bl=_mm512_castps512_ps256(b[j]);
            __m256 ah=_mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(a[j]),1));
            __m256 bh=_mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(b[j]),1));
            wide8 lo=_mm512_cvtps_pd(al)-_mm512_cvtps_pd(bl);
            wide8 hi=_mm512_cvtps_pd(ah)-_mm512_cvtps_pd(bh);
            sum+=lo*lo;
            sum+=hi*hi;
        }
    }
    return totalWide(&sum);
}

// gocc: mxDistanceWide(x unsafe.Pointer, sx unsafe.Pointer, y unsafe.Pointer, sy unsafe.Pointer, blocks int, w int) float64
double mxDistanceWide(const uint8_t *x,const uint8_t *sx,const uint8_t *y,const uint8_t *sy,long blocks,long w) {
    if (w==4) return distanceWide(x,sx,y,sy,blocks,4);
    return distanceWide(x,sx,y,sy,blocks,8);
}
