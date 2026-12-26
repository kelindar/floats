#include "lm_base.h"

#if defined(__AVX512F__)
#define WIDTH 16
#elif defined(__aarch64__)
#define WIDTH 4
#else
#define WIDTH 8
#endif

typedef float samples __attribute__((ext_vector_type(WIDTH)));
typedef uint32_t indices __attribute__((ext_vector_type(WIDTH)));
typedef int32_t signedIx __attribute__((ext_vector_type(WIDTH)));
typedef uint8_t codes __attribute__((ext_vector_type(WIDTH)));
typedef uint16_t pairs __attribute__((ext_vector_type(WIDTH/2)));
typedef uint8_t packed __attribute__((ext_vector_type(WIDTH/2)));

INLINE indices bins8(const uint32_t *table,indices ix) {
#if defined(__AVX512F__)
    return (indices)_mm512_i32gather_epi32((__m512i)ix,table,4);
#elif defined(__aarch64__)
    return (indices){table[ix[0]],table[ix[1]],table[ix[2]],table[ix[3]]};
#else
    return (indices)_mm256_i32gather_epi32((const int*)table,(__m256i)ix,4);
#endif
}

INLINE indices bins4(const uint32_t *table,indices ix) {
#if defined(__AVX512F__)
    return (indices)_mm512_permutexvar_epi32((__m512i)ix,_mm512_loadu_si512(table));
#elif defined(__aarch64__)
    indices offsets=ix*0x04040404u+0x03020100u;
    return (indices)vqtbl4q_u8(vld1q_u8_x4((const uint8_t*)table),(uint8x16_t)offsets);
#else
    __m256i a=_mm256_permutevar8x32_epi32(_mm256_loadu_si256((const __m256i*)table),(__m256i)ix);
    __m256i b=_mm256_permutevar8x32_epi32(_mm256_loadu_si256((const __m256i*)(table+8)),(__m256i)ix);
    return (indices)_mm256_blendv_ps((__m256)a,(__m256)b,(__m256)(ix<<28));
#endif
}

INLINE codes encodeLM(samples v,const uint32_t *table,int w) {
    // Positive ties go down, negative ties go up in magnitude. Move
    // positive inputs down one ULP to use the same inclusive test.
    indices pos=(indices)(v>0);
    indices mag=((indices)v & 0x7fffffff)+pos;
    // A bin contains at most one cut. The high byte gives the upper
    // code and the low 24 bits compare exactly within that bin. The
    // last bin contains no cut, so larger magnitudes saturate there.
    int size=w==4 ? 4 : 64;
    samples a=__builtin_elementwise_min((samples)mag,(samples)(w==4 ? 15.f/4 : 319.f/64));
    indices ix=(indices)__builtin_convertvector(a*size,signedIx);
    indices entry=w==4 ? bins4(table,ix) : bins8(table,ix);
    indices code=(entry>>24)+(indices)((mag&0xffffff)<(entry&0xffffff));
    return __builtin_convertvector(code^(~pos&((1u<<w)-1)),codes);
}

INLINE void encodeLoop(uint8_t *restrict dst,const float *src,const uint32_t *table,long n,float scale,int w) {
    for (long i=0;i<n;i+=WIDTH) {
        samples v;
        __builtin_memcpy(&v,src+i,sizeof(v));
        codes c=encodeLM(v/scale,table,w);
        if (w==4) {
            pairs p=(pairs)c;
            packed out=__builtin_convertvector((p&15)|(p>>4),packed);
            __builtin_memcpy(dst+i/2,&out,sizeof(out));
        } else {
            __builtin_memcpy(dst+i,&c,sizeof(c));
        }
    }
}
