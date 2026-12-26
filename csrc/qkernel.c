#include "qkernel.h"

// gocc: qEncodeSIMD(dst unsafe.Pointer, x unsafe.Pointer, n int, w int) int
long qEncodeSIMD(uint8_t *dst,const float *x,long n,long w) {
    if (w==4) return encode(dst,x,n,4);
    return encode(dst,x,n,8);
}

// gocc: qDecodeSIMD(dst unsafe.Pointer, x unsafe.Pointer, n int, w int)
void qDecodeSIMD(float *dst,const uint8_t *x,long n,long w) {
    if (w==4) decode(dst,x,n,4);
    else decode(dst,x,n,8);
}

// gocc: qReduceSIMD(out unsafe.Pointer, x unsafe.Pointer, y unsafe.Pointer, n int, w int, op int)
void qReduceSIMD(double *out,const uint8_t *x,const void *y,long n,long w,long op) {
    if (w==4) score(out,x,y,n,4,op);
    else score(out,x,y,n,8,op);
}

// gocc: qBatchSIMD(dst unsafe.Pointer, rows unsafe.Pointer, q unsafe.Pointer, count int, w int, scratch unsafe.Pointer) int
long qBatchSIMD(float *dst,const void *rows,const float *q,long count,long w,double *scratch) {
    long n=((const row *)rows)->len/(4*w+2);
    if (w==4) return batch(dst,rows,q,n,count,4,scratch);
    return batch(dst,rows,q,n,count,8,scratch);
}
