#include "lmencode.h"

// gocc: lmEncodeSIMD(dst unsafe.Pointer, src unsafe.Pointer, table unsafe.Pointer, n int, scale float32, w int)
void lmEncodeSIMD(uint8_t *dst,const float *src,const uint32_t *table,long n,float scale,long w) {
    if (w==4) encodeLoop(dst,src,table,n,scale,4);
    else encodeLoop(dst,src,table,n,scale,8);
}

// Use the same eight independent sums and rounding order as portable Go.
// gocc: lmStatsSIMD(src unsafe.Pointer, sums unsafe.Pointer, n int) float32
float lmStatsSIMD(const float *src,double *sums,long n) {
    typedef double doubles __attribute__((ext_vector_type(8)));
    lanes peak=0;
    doubles sum=0;
    for (long i=0;i<n;i+=8) {
        floats8 v;
        __builtin_memcpy(&v,src+i,sizeof(v));
        peak=__builtin_elementwise_max(peak,(lanes)v&0x7fffffff);
        doubles a=__builtin_convertvector(v,doubles);
        sum+=a*a;
    }
    __builtin_memcpy(sums,&sum,sizeof(sum));
    return __builtin_bit_cast(float,__builtin_reduce_max(peak));
}
