#include <arm_neon.h>
#include "narrow.h"
#include "expand.h"

// Go passes complete groups of eight and handles the remaining elements.
// gocc: encode4(dst unsafe.Pointer, src unsafe.Pointer, n int)
void encode4(uint8_t *dst, const float *src, long n) {
    narrow(dst, src, n, 4, 1, 126, 7, 0, 0x1p22f);
}

// gocc: encode8(dst unsafe.Pointer, src unsafe.Pointer, n int)
void encode8(uint8_t *dst, const float *src, long n) {
    narrow(dst, src, n, 8, 3, 120, 126, 127, 0x1p14f);
}

// gocc: encode16(dst unsafe.Pointer, src unsafe.Pointer, n int)
void encode16(uint16_t *dst, const float *src, long n) {
    #pragma clang loop unroll_count(2)
    for (long i = 0; i < n; i += 8) {
        float16x4_t lo = vcvt_f16_f32(vld1q_f32(src+i));
        float16x8_t h = vcvt_high_f16_f32(lo, vld1q_f32(src+i+4));
        vst1q_u16(dst+i, vreinterpretq_u16_f16(h));
    }
}

static inline float32x4x2_t widen(uint16x8_t bits) {
    float16x8_t h = vreinterpretq_f16_u16(bits);
    return (float32x4x2_t){{vcvt_f32_f16(vget_low_f16(h)), vcvt_high_f32_f16(h)}};
}

static inline float32x4x2_t load4(const uint8_t *src) {
    // All E2M1 values have a zero low byte in binary16.
    const uint8x16_t high = {0,0x38,0x3c,0x3e,0x40,0x42,0x44,0x46,
                             0x80,0xb8,0xbc,0xbe,0xc0,0xc2,0xc4,0xc6};
    uint8x8_t ix = vand_u8(vld1_u8(src), vdup_n_u8(15));
    return widen(vshll_n_u8(vqtbl1_u8(high, ix), 8));
}

static inline float32x4x2_t scaled8(const uint8_t *src) {
    // Sign extension places the sign in bit 15 after shifting. Clear the
    // extra sign bit, then toggle 0x3f80 to quiet NaN 0x7e00 for magnitude 127.
    uint8x8_t x = vld1_u8(src);
    uint16x8_t bits = vreinterpretq_u16_s16(vshll_n_s8(vreinterpret_s8_u8(x), 7));
    uint16x8_t h = vandq_u16(bits, vdupq_n_u16(0xbfff));
    uint16x8_t mag = vandq_u16(bits, vdupq_n_u16(0x3f80));
    uint16x8_t nan = vceqq_u16(mag, vdupq_n_u16(0x3f80));
    h = veorq_u16(h, vandq_u16(nan, vdupq_n_u16(0x4180)));
    return widen(h);
}

static inline float32x4x2_t load16(const uint16_t *src) {
    return widen(vld1q_u16(src));
}

// gocc: decode4(dst unsafe.Pointer, src unsafe.Pointer, n int)
void decode4(float *dst, const uint8_t *src, long n) {
    for (long i = 0; i < n; i += 8)
        vst1q_f32_x2(dst+i, load4(src+i));
}

// gocc: dot4(a unsafe.Pointer, b unsafe.Pointer, n int) float32
float dot4(const uint8_t *a, const uint8_t *b, long n) {
    float32x4_t lo = vdupq_n_f32(0), hi = vdupq_n_f32(0);
    for (long i = 0; i < n; i += 8) {
        float32x4x2_t x = load4(a+i), y = load4(b+i);
        lo = vfmaq_f32(lo, x.val[0], y.val[0]);
        hi = vfmaq_f32(hi, x.val[1], y.val[1]);
    }
    return vaddvq_f32(vaddq_f32(lo, hi));
}

// gocc: decode8(dst unsafe.Pointer, src unsafe.Pointer, n int)
void decode8(float *dst, const uint8_t *src, long n) {
    for (long i = 0; i < n; i += 8) {
        float32x4x2_t v = scaled8(src+i);
        v.val[0] = vmulq_n_f32(v.val[0], 256);
        v.val[1] = vmulq_n_f32(v.val[1], 256);
        vst1q_f32_x2(dst+i, v);
    }
}

// gocc: dot8(a unsafe.Pointer, b unsafe.Pointer, n int) float32
float dot8(const uint8_t *a, const uint8_t *b, long n) {
    float32x4_t lo = vdupq_n_f32(0), hi = vdupq_n_f32(0);
    for (long i = 0; i < n; i += 8) {
        float32x4x2_t x = scaled8(a+i), y = scaled8(b+i);
        lo = vfmaq_f32(lo, x.val[0], y.val[0]);
        hi = vfmaq_f32(hi, x.val[1], y.val[1]);
    }
    // Each input is scaled by 2^-8. Undo both factors once per dot product.
    return vaddvq_f32(vaddq_f32(lo, hi)) * 65536;
}

// gocc: decode16(dst unsafe.Pointer, src unsafe.Pointer, n int)
void decode16(float *dst, const uint16_t *src, long n) {
    #pragma clang loop unroll_count(2)
    for (long i = 0; i < n; i += 8)
        vst1q_f32_x2(dst+i, load16(src+i));
}

// gocc: dot16(a unsafe.Pointer, b unsafe.Pointer, n int) float32
float dot16(const uint16_t *a, const uint16_t *b, long n) {
    // Four independent sums keep conversions and fused operations in flight.
    float32x4_t s0 = vdupq_n_f32(0), s1 = vdupq_n_f32(0);
    float32x4_t s2 = vdupq_n_f32(0), s3 = vdupq_n_f32(0);
    long i = 0;
    for (; i+16 <= n; i+=16) {
        float32x4x2_t x = load16(a+i), y = load16(b+i);
        float32x4x2_t u = load16(a+i+8), v = load16(b+i+8);
        s0 = vfmaq_f32(s0, x.val[0], y.val[0]);
        s1 = vfmaq_f32(s1, x.val[1], y.val[1]);
        s2 = vfmaq_f32(s2, u.val[0], v.val[0]);
        s3 = vfmaq_f32(s3, u.val[1], v.val[1]);
    }
    if (i < n) {
        float32x4x2_t x = load16(a+i), y = load16(b+i);
        s0 = vfmaq_f32(s0, x.val[0], y.val[0]);
        s1 = vfmaq_f32(s1, x.val[1], y.val[1]);
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(s0, s2), vaddq_f32(s1, s3)));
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
