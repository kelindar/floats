#include "lmencode.h"

// gocc: lmEncodeWide(dst unsafe.Pointer, src unsafe.Pointer, table unsafe.Pointer, n int, scale float32, w int)
void lmEncodeWide(uint8_t *dst,const float *src,const uint32_t *table,long n,float scale,long w) {
    if (w==4) encodeLoop(dst,src,table,n,scale,4);
    else encodeLoop(dst,src,table,n,scale,8);
}
