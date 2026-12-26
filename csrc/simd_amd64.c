#include <immintrin.h>
#include <stdint.h>
#include "expand.h"

// All kernels operate on complete groups of eight. Go handles tails.
// gocc: encode16(dst unsafe.Pointer, src unsafe.Pointer, n int)
void encode16(uint16_t *dst, const float *src, long n) {
    #pragma clang loop unroll_count(4)
    for (long i=0; i<n; i+=8)
        _mm_storeu_si128((__m128i*)(dst+i), _mm256_cvtps_ph(_mm256_loadu_ps(src+i), 0));
}

// gocc: decode16(dst unsafe.Pointer, src unsafe.Pointer, n int)
void decode16(float *dst, const uint16_t *src, long n) {
    #pragma clang loop unroll_count(4)
    for (long i=0; i<n; i+=8)
        _mm256_storeu_ps(dst+i, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(src+i))));
}

static inline __m256 load4(const uint8_t *src) {
    __m256i ix = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)src));
    __m256 mag = _mm256_permutevar8x32_ps(_mm256_setr_ps(0,.5,1,1.5,2,3,4,6), ix);
    __m256i sign = _mm256_slli_epi32(_mm256_and_si256(ix,_mm256_set1_epi32(8)),28);
    return _mm256_or_ps(mag, _mm256_castsi256_ps(sign));
}

static inline __m256 scaled8(const uint8_t *src) {
    // Sign extension places the sign in bit 15 after shifting. Clear the
    // extra sign bit, then toggle 0x3f80 to quiet NaN 0x7e00 for magnitude 127.
    __m128i x = _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i*)src));
    __m128i h = _mm_and_si128(_mm_slli_epi16(x, 7), _mm_set1_epi16(0xbfff));
    __m128i mag = _mm_and_si128(x, _mm_set1_epi16(127));
    __m128i nan = _mm_cmpeq_epi16(mag, _mm_set1_epi16(127));
    h = _mm_xor_si128(h, _mm_and_si128(nan, _mm_set1_epi16(0x4180)));
    return _mm256_cvtph_ps(h);
}

// gocc: decode4(dst unsafe.Pointer, src unsafe.Pointer, n int)
void decode4(float *dst, const uint8_t *src, long n) {
    for (long i=0; i<n; i+=8)
        _mm256_storeu_ps(dst+i, load4(src+i));
}

// gocc: decode8(dst unsafe.Pointer, src unsafe.Pointer, n int)
void decode8(float *dst, const uint8_t *src, long n) {
    long i=0;
    for (; i+16<=n; i+=16) {
        halves16 h=expand8x16(src+i);
        _mm256_storeu_ps(dst+i, _mm256_cvtph_ps((__m128i)h.lo)*256);
        _mm256_storeu_ps(dst+i+8, _mm256_cvtph_ps((__m128i)h.hi)*256);
    }
    if (i<n)
        _mm256_storeu_ps(dst+i, scaled8(src+i)*256);
}

#include "narrow.h"

// gocc: encode4(dst unsafe.Pointer, src unsafe.Pointer, n int)
void encode4(uint8_t *dst, const float *src, long n) {
    narrow(dst, src, n, 4, 1, 126, 7, 0, 0x1p22f);
}

// gocc: encode8(dst unsafe.Pointer, src unsafe.Pointer, n int)
void encode8(uint8_t *dst, const float *src, long n) {
    narrow(dst, src, n, 8, 3, 120, 126, 127, 0x1p14f);
}

static inline __m256 load16(const uint16_t *src) {
    return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)src));
}

static inline float reduce(__m256 sum) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum,1));
    s = _mm_hadd_ps(s,s);
    return _mm_cvtss_f32(_mm_hadd_ps(s,s));
}

// gocc: dot4(a unsafe.Pointer, b unsafe.Pointer, n int) float32
float dot4(const uint8_t *a, const uint8_t *b, long n) {
    __m256 sum = _mm256_setzero_ps();
    for (long i=0; i<n; i+=8)
        sum = _mm256_add_ps(sum, _mm256_mul_ps(load4(a+i), load4(b+i)));
    return reduce(sum);
}

// gocc: dot8(a unsafe.Pointer, b unsafe.Pointer, n int) float32
float dot8(const uint8_t *a, const uint8_t *b, long n) {
    __m256 sum = _mm256_setzero_ps();
    long i=0;
    for (; i+16<=n; i+=16) {
        halves16 x=expand8x16(a+i), y=expand8x16(b+i);
        sum += __builtin_convertvector(x.lo,floats8)*__builtin_convertvector(y.lo,floats8);
        sum += __builtin_convertvector(x.hi,floats8)*__builtin_convertvector(y.hi,floats8);
    }
    if (i<n)
        sum += scaled8(a+i)*scaled8(b+i);
    // Each input is scaled by 2^-8. Undo both factors once per dot product.
    return reduce(sum) * 65536;
}

// gocc: dot16(a unsafe.Pointer, b unsafe.Pointer, n int) float32
float dot16(const uint16_t *a, const uint16_t *b, long n) {
    __m256 lo = _mm256_setzero_ps(), hi = _mm256_setzero_ps();
    long i = 0;
    for (; i+16 <= n; i+=16) {
        lo = _mm256_add_ps(lo, _mm256_mul_ps(load16(a+i), load16(b+i)));
        hi = _mm256_add_ps(hi, _mm256_mul_ps(load16(a+i+8), load16(b+i+8)));
    }
    if (i < n)
        lo = _mm256_add_ps(lo, _mm256_mul_ps(load16(a+i), load16(b+i)));
    return reduce(_mm256_add_ps(lo, hi));
}

#include "vector.h"

// gocc: sumSIMD(x unsafe.Pointer, n int, w int) float32
float sumSIMD(const void *x, long n, long w) {
    if (w == 4) return sumLoop(x, n, 4, 0);
    else if (w == 8) return sumLoop(x, n, 8, 0);
    else return sumLoop(x, n, 16, 0);
}

// gocc: squaresSIMD(x unsafe.Pointer, n int, w int) float32
float squaresSIMD(const void *x, long n, long w) {
    if (w == 4) return sumLoop(x, n, 4, 1);
    else if (w == 8) return sumLoop(x, n, 8, 1);
    else return sumLoop(x, n, 16, 1);
}

// gocc: dot32SIMD(x unsafe.Pointer, z unsafe.Pointer, n int, w int) float32
float dot32SIMD(const void *x, const float *z, long n, long w) {
    if (w == 4) return dot32Loop(x, z, n, 4);
    else if (w == 8) return dot32Loop(x, z, n, 8);
    else return dot32Loop(x, z, n, 16);
}

// gocc: distanceSIMD(x unsafe.Pointer, y unsafe.Pointer, n int, w int) float32
float distanceSIMD(const void *x, const void *y, long n, long w) {
    if (w == 4) return distanceLoop(x, y, n, 4);
    else if (w == 8) return distanceLoop(x, y, n, 8);
    else return distanceLoop(x, y, n, 16);
}

// gocc: cosineSIMD(o unsafe.Pointer, x unsafe.Pointer, y unsafe.Pointer, n int, w int)
void cosineSIMD(float *o, const void *x, const void *y, long n, long w) {
    if (w == 4) cosineLoop(o, x, y, n, 4);
    else if (w == 8) cosineLoop(o, x, y, n, 8);
    else cosineLoop(o, x, y, n, 16);
}

// gocc: minmaxSIMD(o unsafe.Pointer, x unsafe.Pointer, n int, w int)
void minmaxSIMD(float *o, const void *x, long n, long w) {
    if (w == 4) minmaxLoop(o, x, n, 4);
    else if (w == 8) minmaxLoop(o, x, n, 8);
    else minmaxLoop(o, x, n, 16);
}

// gocc: scaleSIMD(d unsafe.Pointer, x unsafe.Pointer, n int, f float32, w int)
void scaleSIMD(void *d, const void *x, long n, float f, long w) {
    if (w == 4) scaleLoop(d, x, n, f, 4, 0);
    else if (w == 8) scaleLoop(d, x, n, f, 8, 0);
    else scaleLoop(d, x, n, f, 16, 0);
}

// gocc: normalizeSIMD(d unsafe.Pointer, x unsafe.Pointer, n int, f float32, w int)
void normalizeSIMD(void *d, const void *x, long n, float f, long w) {
    if (w == 4) scaleLoop(d, x, n, f, 4, 1);
    else if (w == 8) scaleLoop(d, x, n, f, 8, 1);
    else scaleLoop(d, x, n, f, 16, 1);
}

// gocc: flatBatchSIMD(out unsafe.Pointer, rows unsafe.Pointer, query unsafe.Pointer, n int, w int)
void flatBatchSIMD(float *out,const uint8_t **rows,const float *query,long n,long w) {
    if (w==8) flatBatch(out,rows,query,n,8);
    else flatBatch(out,rows,query,n,16);
}
