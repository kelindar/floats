#include "lm_reduce.h"

INLINE lmValues lmRead4(const uint8_t *x,const float *book) {
#ifdef __AVX512F__
    // VPERMPS consumes the low four bits, including on even lanes
    // where unpacking retained the other nibble.
    __m128i p=_mm_loadl_epi64((const __m128i *)x);
    __m128i ix=_mm_unpacklo_epi8(p,_mm_srli_epi16(p,4));
    return _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(ix),_mm512_loadu_ps(book));
#elif defined(__aarch64__)
    // Transpose once so each TBL fetches one byte of all eight values.
    uint8x16x4_t t=vld4q_u8((const uint8_t *)book);
    uint32_t raw;
    __builtin_memcpy(&raw,x,4);
    uint8x8_t p=vcreate_u8(raw);
    uint8x8_t ix=vzip1_u8(p&15,p>>4);
    uint8x8_t a=vqtbl1_u8(t.val[0],ix), b=vqtbl1_u8(t.val[1],ix);
    uint8x8_t c=vqtbl1_u8(t.val[2],ix), d=vqtbl1_u8(t.val[3],ix);
    uint16x8_t lo=vreinterpretq_u16_u8(vcombine_u8(vzip1_u8(a,b),vzip2_u8(a,b)));
    uint16x8_t hi=vreinterpretq_u16_u8(vcombine_u8(vzip1_u8(c,d),vzip2_u8(c,d)));
    lmValues v;
    v.lo=vreinterpretq_f32_u16(vzip1q_u16(lo,hi));
    v.hi=vreinterpretq_f32_u16(vzip2q_u16(lo,hi));
    return v;
#else
    // Each permutation uses the low three bits. Bit three selects
    // the upper half of the codebook.
    __m128i p=_mm_loadu_si32(x);
    __m256i ix=_mm256_cvtepu8_epi32(_mm_unpacklo_epi8(p,_mm_srli_epi16(p,4)));
    __m256 a=_mm256_permutevar8x32_ps(_mm256_loadu_ps(book),ix);
    __m256 b=_mm256_permutevar8x32_ps(_mm256_loadu_ps(book+8),ix);
    return _mm256_blendv_ps(a,b,_mm256_castsi256_ps(_mm256_slli_epi32(ix,28)));
#endif
}

INLINE lmValues lmRead8(const uint8_t *x,const float *book) {
#ifdef __AVX512F__
    // Symmetry puts all magnitudes in eight registers. Fold indices
    // 128..255 onto 127..0, then apply the original index's sign bit.
    __m512i raw=_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)x));
    __m512i ix=raw^_mm512_srai_epi32(raw,31);
    __mmask16 bit5=_mm512_test_epi32_mask(ix,_mm512_set1_epi32(32));
    __mmask16 bit6=_mm512_test_epi32_mask(ix,_mm512_set1_epi32(64));
    __m512 a=_mm512_permutex2var_ps(_mm512_loadu_ps(book),ix,_mm512_loadu_ps(book+16));
    __m512 b=_mm512_permutex2var_ps(_mm512_loadu_ps(book+32),ix,_mm512_loadu_ps(book+48));
    __m512 c=_mm512_permutex2var_ps(_mm512_loadu_ps(book+64),ix,_mm512_loadu_ps(book+80));
    __m512 d=_mm512_permutex2var_ps(_mm512_loadu_ps(book+96),ix,_mm512_loadu_ps(book+112));
    __m512 u=_mm512_mask_blend_ps(bit6,_mm512_mask_blend_ps(bit5,a,b),_mm512_mask_blend_ps(bit5,c,d));
    return _mm512_castsi512_ps(_mm512_castps_si512(u)^(raw&_mm512_set1_epi32(0x80000000)));
#elif defined(__aarch64__)
    lmValues a;
    #pragma clang loop unroll(full)
    for (int j=0;j<LM_LANES;j++) a[j]=book[x[j]];
    return a;
#else
    __m256i ix=_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)x));
    return _mm256_i32gather_ps(book,ix,4);
#endif
}

INLINE lmValues lmRead(const uint8_t *x,const float *book,int w) {
    if (w==4) return lmRead4(x,book);
    return lmRead8(x,book);
}

INLINE void lmDecode(float *restrict dst,const uint8_t *x,const float *book,long n,float scale,int w) {
    for (long i=0;i<n;i+=LM_LANES,x+=LM_LANES*w/8) {
        lmValues a=lmRead(x,book,w)*scale;
        __builtin_memcpy(dst+i,&a,sizeof(a));
    }
}

// Two independent accumulators hide FMA latency in the lookup-only path.
INLINE void lmMixed4(double *out,const uint8_t *x,const uint8_t *q,const float *book,long n) {
    lmValues a=0,b=0;
    for (;n>=2*LM_LANES;n-=2*LM_LANES,x+=LM_LANES,q+=2*sizeof(a)) {
        lmValues u,v;
        __builtin_memcpy(&u,q,sizeof(u));
        __builtin_memcpy(&v,q+sizeof(u),sizeof(v));
        a+=lmRead4(x,book)*u;
        b+=lmRead4(x+LM_LANES/2,book)*v;
    }
    if (n) {
        lmValues u;
        __builtin_memcpy(&u,q,sizeof(u));
        a+=lmRead4(x,book)*u;
    }
    lmSums sum=__builtin_convertvector(a+b,lmSums);
    out[0]=lmTotal(&sum);
    out[1]=out[2]=0;
}

// op 0..2 use a float32 query. Other operations read two compressed
// operands, except Norm (5), which needs only x. Instantiate each loop
// with a constant operation to keep the inner loop branch-free.
INLINE void lmLoop(double *out,const uint8_t *x,const uint8_t *y,const float *book,long n,int w,int op) {
    lmValues dot=0;
    lmSums xy=0,xx=0,yy=0;
    for (long i=0;i<n;i+=LM_LANES,x+=LM_LANES*w/8) {
        lmValues a=lmRead(x,book,w), b;
        if (op<3) {
            __builtin_memcpy(&b,y,sizeof(b));
            y+=sizeof(b);
        } else if (op!=5) {
            b=lmRead(y,book,w);
            y+=LM_LANES*w/8;
        }
        if (op==0 || op==3) {
            dot+=a*b;
        } else if (op==6) {
            // Match Decode's float32 rounding before widening.
            lmSums d=__builtin_convertvector(a*(float)out[1],lmSums)-__builtin_convertvector(b*(float)out[2],lmSums);
            xy+=d*d;
        } else {
            lmSums u=__builtin_convertvector(a,lmSums);
            xx+=u*u;
            if (op!=5) {
                lmSums v=__builtin_convertvector(b,lmSums);
                xy+=u*v;
                if (op!=1) yy+=v*v;
            }
        }
    }
    if (op==0 || op==3) xy=__builtin_convertvector(dot,lmSums);
    out[0]=lmTotal(&xy);
    out[1]=lmTotal(&xx);
    out[2]=lmTotal(&yy);
}

INLINE void lmSearch(double *out,const uint8_t *x,const uint8_t *y,const float *book,long n,int w,int op) {
    if (op==0 && w==4) lmMixed4(out,x,y,book,n);
    else if (op==0) lmLoop(out,x,y,book,n,w,0);
    else if (op==1) lmLoop(out,x,y,book,n,w,1);
    else if (op==2) lmLoop(out,x,y,book,n,w,2);
    else if (op==3) lmLoop(out,x,y,book,n,w,3);
    else if (op==4) lmLoop(out,x,y,book,n,w,4);
    else if (op==5) lmLoop(out,x,y,book,n,w,5);
    else lmLoop(out,x,y,book,n,w,6);
}
