// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

#include "qblocks.h"

typedef float values __attribute__((ext_vector_type(16)));
typedef unsigned uints __attribute__((ext_vector_type(16)));
typedef float floats __attribute__((ext_vector_type(8)));

typedef _Float16 halves __attribute__((ext_vector_type(16)));

// The signed peak in Q4 is the first maximum by magnitude. A zero
// block always starts with a positive zero peak, even for negative zeros.
INLINE unsigned first(uints a,uints b,unsigned peak) {
#ifdef __aarch64__
    const uints index={0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
    // Prefer positions in the first half, using 32+lane for nonmatches.
    uints second=32-((uints)(b==peak)&16);
    uints pos=index+((uints)(a!=peak)&second);
    return __builtin_reduce_min(pos);
#elif defined(__AVX512F__)
    unsigned lo=_mm512_cmpeq_epi32_mask((__m512i)a,_mm512_set1_epi32(peak));
    unsigned hi=_mm512_cmpeq_epi32_mask((__m512i)b,_mm512_set1_epi32(peak));
    return __builtin_ctz(lo | hi<<16);
#else
    unsigned lo=_mm256_movemask_ps((__m256)(a.lo==peak));
    unsigned hi=_mm256_movemask_ps((__m256)(a.hi==peak));
    unsigned r=_mm256_movemask_ps((__m256)(b.lo==peak));
    unsigned s=_mm256_movemask_ps((__m256)(b.hi==peak));
    return __builtin_ctz(lo | hi<<8 | r<<16 | s<<24);
#endif
}

INLINE ints quantize(values a,int w) {
    if (w==4) {
        ints v=__builtin_convertvector(a+8.5f,ints);
        return __builtin_elementwise_min(v,(ints)15);
    }
    // roundf ties away from zero. Adding the predecessor of 0.5
    // keeps the predecessor of 0.5 itself from rounding up to 1.
    values bias=(values)(((uints)a&0x80000000u)|0x3effffffu);
    return __builtin_convertvector(a+bias,ints);
}

INLINE void encode(uint8_t *dst,const void *src,long n,int w,int half) {
    const uint8_t *x=src;
    for (long i=0;i<n;i++,dst+=4*w+2,x+=(half?64:128)) {
        values a,b;
        if (half) {
            halves l,h;
            __builtin_memcpy(&l,x,32);
            __builtin_memcpy(&h,x+32,32);
            a=__builtin_convertvector(l,values);
            b=__builtin_convertvector(h,values);
        } else {
            __builtin_memcpy(&a,x,64);
            __builtin_memcpy(&b,x+64,64);
        }
        uints u=(uints)a&0x7fffffff,v=(uints)b&0x7fffffff;
        unsigned peak=__builtin_reduce_max(__builtin_elementwise_max(u,v));
        // A nonfinite input invalidates only its own block.
        if (peak>=0x7f800000u) {
            dst[0]=0;
            dst[1]=0x7e;
            __builtin_memset(dst+2,0,w*4);
            continue;
        }
        // GGML zero blocks use -0 and offset code 8 in Q4, +0 and 0 in Q8.
        if (!peak) {
            dst[0]=0;
            dst[1]=w==4?0x80:0;
            __builtin_memset(dst+2,w==4?0x88:0,w*4);
            continue;
        }
        // Compute the reciprocal while Q4 resolves the first signed peak.
        // 2^-128 is the largest binary32 value whose reciprocal overflows.
        float d=__builtin_bit_cast(float,peak)/(w==4 ? 8 : 127);
        float id=d>0x1p-128f ? 1.0f/d : 0;
        if (w==4) {
            unsigned j=first(u,v,peak);
            float signedPeak=half?scale(x+2*j):((const float *)x)[j];
            d=signedPeak/-8;
            id=__builtin_copysignf(id,d);
        }
        _Float16 scale16=d;
        __builtin_memcpy(dst,&scale16,2);
        ints lo=quantize(a*id,w),hi=quantize(b*id,w);
        if (w==4) {
            // Pair positions i and i+16 before narrowing once.
            packed p=__builtin_convertvector(lo|(hi<<4),packed);
            __builtin_memcpy(dst+2,&p,16);
        } else {
            packed l=__builtin_convertvector(lo,packed),h=__builtin_convertvector(hi,packed);
            __builtin_memcpy(dst+2,&l,16);
            __builtin_memcpy(dst+18,&h,16);
        }
    }
}

INLINE void decode(void *out,const uint8_t *x,long n,int w,int half) {
    uint8_t *dst=out;
    for (long i=0;i<n;i++,x+=4*w+2,dst+=(half?64:128)) {
        float d=scale(x);
        values lo,hi;
#ifdef __AVX512F__
        if (w==4) {
            // Scale the sixteen possible values once. VPERMPS uses
            // only the low four bits of each lane as the lookup index.
            const values table={-8,-7,-6,-5,-4,-3,-2,-1,0,1,2,3,4,5,6,7};
            packed p;
            __builtin_memcpy(&p,x+2,16);
            uints ix=__builtin_convertvector(p,uints);
            values lut=table*d;
            lo=_mm512_permutexvar_ps((__m512i)ix,lut);
            hi=_mm512_permutexvar_ps((__m512i)(ix>>4),lut);
        } else
#endif
        {
            codes a=unpack(x,w);
            lo=__builtin_convertvector(a.lo,values)*d;
            hi=__builtin_convertvector(a.hi,values)*d;
        }
        if (half) {
            halves l=__builtin_convertvector(lo,halves),h=__builtin_convertvector(hi,halves);
            __builtin_memcpy(dst,&l,32);
            __builtin_memcpy(dst+32,&h,32);
        } else {
            __builtin_memcpy(dst,&lo,64);
            __builtin_memcpy(dst+64,&hi,64);
        }
    }
}

INLINE wide query(const float *p) {
    floats a;
    __builtin_memcpy(&a,p,32);
    return __builtin_convertvector(a,wide);
}

#ifdef __AVX512F__
// Load only the bytes needed for one vector of doubles.
INLINE parts packed8(const uint8_t *x) {
    typedef uint8_t bytes8 __attribute__((ext_vector_type(8)));
    bytes8 a;
    __builtin_memcpy(&a,x,8);
    return __builtin_convertvector(a,parts);
}

INLINE wide signed8(const uint8_t *x) {
    typedef int8_t bytes8 __attribute__((ext_vector_type(8)));
    bytes8 a;
    __builtin_memcpy(&a,x,8);
    return __builtin_convertvector(a,wide);
}
#endif

// Contraction is confined to reductions. In particular, encoding
// must round the product before adding the GGML decision bias.
INLINE wide addBlock(wide sum,const uint8_t *x,int w,wide p,wide r,wide s,wide t,acc *xx) {
#pragma clang fp contract(fast)
    double d=scale(x);
    wide a,b,c,e;
#ifdef __AVX512F__
    if (w==4 && xx) {
        // Each nibble indexes (code-8)^2. Two squares fit in one
        // unsigned byte, including the pair (-8,-8).
        __m128i lut=_mm_setr_epi8(64,49,36,25,16,9,4,1,0,1,4,9,16,25,36,49);
        packed u;
        __builtin_memcpy(&u,x+2,16);
        packed lo=u&15,hi=u>>4;
        __m128i squares=_mm_add_epi8(_mm_shuffle_epi8(lut,(__m128i)lo),
                                     _mm_shuffle_epi8(lut,(__m128i)hi));
        __m128i sums=_mm_sad_epu8(squares,_mm_setzero_si128());
        *xx+=_mm512_cvtepi32_pd(_mm256_zextsi128_si256(sums))*(d*d);
        // Clang shares the nibble extraction with the lookup above.
        codes k=unpack(x,4);
        a=__builtin_convertvector(k.lo.lo,wide);
        b=__builtin_convertvector(k.lo.hi,wide);
        c=__builtin_convertvector(k.hi.lo,wide);
        e=__builtin_convertvector(k.hi.hi,wide);
    } else if (w==4) {
        // Dot alone can widen directly without cross-lane shuffles.
        parts u=packed8(x+2),v=packed8(x+10);
        a=__builtin_convertvector((u&15)-8,wide);
        b=__builtin_convertvector((v&15)-8,wide);
        c=__builtin_convertvector((u>>4)-8,wide);
        e=__builtin_convertvector((v>>4)-8,wide);
    } else {
        a=signed8(x+2);
        b=signed8(x+10);
        c=signed8(x+18);
        e=signed8(x+26);
        if (xx) *xx+=(a*a+(b*b+(c*c+e*e)))*(d*d);
    }
#else
    codes k=unpack(x,w);
    a=__builtin_convertvector(k.lo.lo,wide);
    b=__builtin_convertvector(k.lo.hi,wide);
    c=__builtin_convertvector(k.hi.lo,wide);
    e=__builtin_convertvector(k.hi.hi,wide);
    if (xx) *xx+=dot(k,k)*(d*d);
#endif
    return sum+((a*p+b*r)+(c*s+e*t))*d;
}

INLINE double mixed(double *out,const uint8_t *x,const float *q,long n,int w,int op) {
#pragma clang fp contract(fast)
    wide xy=0,yy=0;
    acc xx=0;
    for (long i=0;i<n;i++,x+=4*w+2,q+=32) {
        wide p=query(q),r=query(q+8),s=query(q+16),t=query(q+24);
        xy=addBlock(xy,x,w,p,r,s,t,op?&xx:0);
        if (op==2) yy+=(p*p+r*r)+(s*s+t*t);
    }
    if (op) {
        out[1]=finish(xx);
        out[2]=total(yy);
    }
    return total(xy);
}

INLINE void score(double *out,const uint8_t *x,const void *y,long n,int w,int op) {
    if (op==0) out[0]=mixed(out,x,y,n,w,0);
    else if (op==1) out[0]=mixed(out,x,y,n,w,1);
    else if (op==2) out[0]=mixed(out,x,y,n,w,2);
    else pairs(out,x,y,n,w,op);
}

typedef struct { const uint8_t *data; long len,cap; } row;
// The inverse query norm is strictly positive for cosine. Zero selects
// plain dot products. IEEE division propagates zero norms and invalid scales.
INLINE float cosineScore(double xy,double xx,double inv) {
    double v=xy*inv/__builtin_sqrt(xx);
    return v>1?1:(v< -1?-1:v);
}

#ifdef __AVX2__
// Either sign of binary16 zero cancels the entire block. The query
// norm check in CosineBatch has already ruled out NaN and infinity.
INLINE int zeroScale(const uint8_t *x) {
    uint16_t bits;
    __builtin_memcpy(&bits,x,sizeof(bits));
    return !(bits&0x7fff);
}

INLINE wide preparedBlock(wide sum,const uint8_t *x,int w,const double *q,acc *xx) {
    wide lanes[4];
    __builtin_memcpy(lanes,q,sizeof(lanes));
    return addBlock(sum,x,w,lanes[0],lanes[1],lanes[2],lanes[3],xx);
}
#endif

INLINE long batch(float *out,const row *rows,const float *q,long n,long count,int w,double *scratch,double inv) {
    long i=0;
#ifdef __AVX2__
    // Widen a bounded query once. Keep each row sequential so the
    // hardware prefetcher sees one stream even on large scans.
    if (scratch) {
        for (long j=0;j<n*32;j++) scratch[j]=q[j];
        for (;i<count;i++) {
            const uint8_t *x=rows[i].data;
            wide sum=0;
            acc xx=0;
            if (n>=4) {
                // Hardware streams adjacent rows. For scattered storage,
                // request the next row while scoring this one.
                long bytes=n*(4*w+2);
                if (i+1<count && rows[i+1].data!=x+bytes) {
                    for (long offset=0;offset<bytes;offset+=64)
                        __builtin_prefetch(rows[i+1].data+offset);
                }
            }
            // Probe both ends to detect leading or trailing zero blocks.
            // Keep the dense loop free of per-block branches.
            if (inv && (zeroScale(x) || zeroScale(x+(n-1)*(4*w+2)))) {
                for (long j=0;j<n;j++,x+=4*w+2) {
                    if (!zeroScale(x))
                        sum=preparedBlock(sum,x,w,scratch+j*32,&xx);
                }
            } else if (inv && n>=4) {
#ifdef __AVX512F__
                // Overlap unpacking and code squares across blocks while
                // preserving the order of the two float64 reductions.
                #pragma clang loop unroll_count(4)
#endif
                for (long j=0;j<n;j++,x+=4*w+2)
                    sum=preparedBlock(sum,x,w,scratch+j*32,&xx);
            } else {
                for (long j=0;j<n;j++,x+=4*w+2)
                    sum=preparedBlock(sum,x,w,scratch+j*32,inv?&xx:0);
            }
            double v=total(sum);
            if (inv) out[i]=cosineScore(v,finish(xx),inv);
            else {
                if (!__builtin_isfinite(v)) return 0;
                out[i]=v;
            }
        }
        return 1;
    }
#endif
#ifdef __AVX512F__
    // Q8 cosine and Q4 dot share widened query lanes across two rows.
    if (inv ? w==8 : w==4) {
        for (;i+1<count;i+=2) {
            wide a=0,b=0;
            acc aa=0,bb=0;
            const uint8_t *u=rows[i].data,*v=rows[i+1].data;
            for (long j=0;j<n;j++,u+=4*w+2,v+=4*w+2) {
                const float *f=q+j*32;
                wide p=query(f),r=query(f+8),s=query(f+16),t=query(f+24);
                a=addBlock(a,u,w,p,r,s,t,inv?&aa:0);
                b=addBlock(b,v,w,p,r,s,t,inv?&bb:0);
            }
            double x=total(a),y=total(b);
            if (inv) {
                out[i]=cosineScore(x,finish(aa),inv);
                out[i+1]=cosineScore(y,finish(bb),inv);
                continue;
            }
            if (!__builtin_isfinite(x+y)) return 0;
            out[i]=x;
            out[i+1]=y;
        }
    }
#endif
    for (;i<count;i++) {
        if (inv) {
            double norms[3];
            double v=mixed(norms,rows[i].data,q,n,w,1);
            out[i]=cosineScore(v,norms[1],inv);
            continue;
        }
        double v=mixed(0,rows[i].data,q,n,w,0);
        if (!__builtin_isfinite(v)) return 0;
        out[i]=v;
    }
    return 1;
}
