#include "qkernel.h"

// gocc: qEncodeSIMD(dst unsafe.Pointer, x unsafe.Pointer, n int, w int)
void qEncodeSIMD(uint8_t *dst,const float *x,long n,long w) {
    if (w==4) encode(dst,x,n,4,0);
    else encode(dst,x,n,8,0);
}

// gocc: qDecodeSIMD(dst unsafe.Pointer, x unsafe.Pointer, n int, w int)
void qDecodeSIMD(float *dst,const uint8_t *x,long n,long w) {
    if (w==4) decode(dst,x,n,4,0);
    else decode(dst,x,n,8,0);
}

// gocc: qReduceSIMD(out unsafe.Pointer, x unsafe.Pointer, y unsafe.Pointer, n int, w int, op int)
void qReduceSIMD(double *out,const uint8_t *x,const void *y,long n,long w,long op) {
    if (w==4) score(out,x,y,n,4,op);
    else score(out,x,y,n,8,op);
}

// gocc: qBatchSIMD(dst unsafe.Pointer, rows unsafe.Pointer, q unsafe.Pointer, count int, w int, scratch unsafe.Pointer, inv float64) int
long qBatchSIMD(float *dst,const void *rows,const float *q,long count,long w,double *scratch,double inv) {
    long n=((const row *)rows)->len/(4*w+2);
    if (inv!=0) {
        if (w==4) return batch(dst,rows,q,n,count,4,scratch,inv);
        return batch(dst,rows,q,n,count,8,scratch,inv);
    }
    if (w==4) return batch(dst,rows,q,n,count,4,scratch,0);
    return batch(dst,rows,q,n,count,8,scratch,0);
}

// gocc: qConvertSIMD(dst unsafe.Pointer, x unsafe.Pointer, n int, dw int, sw int)
void qConvertSIMD(void *dst,const void *x,long n,long dw,long sw) {
    if (dw==4) encode(dst,x,n,4,1);
    else if (dw==8) encode(dst,x,n,8,1);
    else if (sw==4) decode(dst,x,n,4,1);
    else decode(dst,x,n,8,1);
}
