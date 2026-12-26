#include "lmsearch.h"

// gocc: lmDecodeWide(dst unsafe.Pointer, x unsafe.Pointer, book unsafe.Pointer, n int, scale float32, w int)
void lmDecodeWide(float *dst,const uint8_t *x,const float *book,long n,float scale,long w) {
    if (w==4) lmDecode(dst,x,book,n,scale,4);
    else lmDecode(dst,x,book,n,scale,8);
}

// gocc: lmSearch4Wide(out unsafe.Pointer, x unsafe.Pointer, y unsafe.Pointer, book unsafe.Pointer, n int, op int)
void lmSearch4Wide(double *out,const uint8_t *x,const uint8_t *y,const float *book,long n,long op) {
    lmSearch(out,x,y,book,n,4,op);
}

// gocc: lmSearch8Wide(out unsafe.Pointer, x unsafe.Pointer, y unsafe.Pointer, book unsafe.Pointer, n int, op int)
void lmSearch8Wide(double *out,const uint8_t *x,const uint8_t *y,const float *book,long n,long op) {
    lmSearch(out,x,y,book,n,8,op);
}
