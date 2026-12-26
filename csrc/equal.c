#include "dot.h"
#include "expand.h"

// E2M1, E4M3FN and binary16 all have unique encodings except signed
// zeros and NaNs. Ignore a sign only if both magnitudes are zero.
// A NaN differs even from itself, so check the left input for NaNs too.
INLINE int sameCodes(const uint8_t *x,const uint8_t *y,int w) {
    bytes16 a,b;
    __builtin_memcpy(&a,x,16);
    __builtin_memcpy(&b,y,16);
    bytes16 mask=a|b;
    if (w==4) {
        bytes16 lo=(bytes16)((mask&7)!=0)&15;
        bytes16 hi=(bytes16)((mask&112)!=0)&240;
        return __builtin_reduce_or((a^b)&(lo|hi))==0;
    }
    if (w==8) {
        bytes16 diff=(a^b)&(bytes16)((mask&127)!=0);
        return __builtin_reduce_or(diff|(bytes16)((a&127)==127))==0;
    }
    words u=(words)a,v=(words)b;
    words diff=(u^v)&(words)(((u|v)&0x7fff)!=0);
    return __builtin_reduce_or(diff|(words)((u&0x7fff)>0x7c00))==0;
}

// gocc: equalSIMD(x unsafe.Pointer, y unsafe.Pointer, bytes int, w int) int
long equalSIMD(const uint8_t *x,const uint8_t *y,long bytes,long w) {
    for (long i=0;i<bytes;i+=16)
        if (!sameCodes(x+i,y+i,w)) return 0;
    return 1;
}

INLINE float factor(uint8_t e) {
    return e==255 ? asFloat(0x7fc00000) : (float)power(e-127);
}

INLINE lanes compareHalf(halves16 a,halves16 b,float s,float t) {
    floats8 x=__builtin_convertvector(a.lo,floats8)*256;
    floats8 y=__builtin_convertvector(b.lo,floats8)*256;
    floats8 u=__builtin_convertvector(a.hi,floats8)*256;
    floats8 v=__builtin_convertvector(b.hi,floats8)*256;
    return (x*s!=y*t)|(u*s!=v*t);
}

INLINE lanes compareUnits(signed16 a,signed16 b,float s,float t) {
    floats8 x=__builtin_convertvector(a.lo,floats8);
    floats8 y=__builtin_convertvector(b.lo,floats8);
    floats8 u=__builtin_convertvector(a.hi,floats8);
    floats8 v=__builtin_convertvector(b.hi,floats8);
    return (x*s!=y*t)|(u*s!=v*t);
}

// Equal scales preserve equality unless a decoded product can overflow.
// E4M3FN tops out at 448 and E2M1 at 6. Larger scales can make different
// codes decode to the same infinity. Compare the actual float32 results.
INLINE int sameBlock(const uint8_t *x,const uint8_t *y,uint8_t sx,uint8_t sy,int w) {
    if (sx==sy && sx<=(w==4?252:246)) {
        if (w==4) return sameCodes(x,y,4);
        return sameCodes(x,y,8)&sameCodes(x+16,y+16,8);
    }
    float s=factor(sx),t=factor(sy);
    lanes diff;
    if (w==4) {
        bytes16 a,b;
        __builtin_memcpy(&a,x,16);
        __builtin_memcpy(&b,y,16);
        diff=compareUnits(units(a&15),units(b&15),s*.5f,t*.5f);
        diff|=compareUnits(units(a>>4),units(b>>4),s*.5f,t*.5f);
    } else {
        diff=compareHalf(expand8x16(x),expand8x16(y),s,t);
        diff|=compareHalf(expand8x16(x+16),expand8x16(y+16),s,t);
    }
    return __builtin_reduce_or(diff)==0;
}

// gocc: mxEqualSIMD(x unsafe.Pointer, sx unsafe.Pointer, y unsafe.Pointer, sy unsafe.Pointer, blocks int, w int) int
long mxEqualSIMD(const uint8_t *x,const uint8_t *sx,const uint8_t *y,const uint8_t *sy,long blocks,long w) {
    for (long i=0;i<blocks;i++) {
        if (!sameBlock(x,y,sx[i],sy[i],w)) return 0;
        x+=4*w;
        y+=4*w;
    }
    return 1;
}
