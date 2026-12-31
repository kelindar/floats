// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

#include <stdint.h>
#include "../../csrc/lanes.h"

// E2M1, E4M3FN and binary16 all have unique encodings except signed
// zeros and NaNs. Ignore a sign only if both magnitudes are zero.
// A NaN differs even from itself, so check the left input for NaNs too.
static inline int sameCodes(const uint8_t *x,const uint8_t *y,int w) {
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
    if (w==32) {
        typedef float f4 __attribute__((ext_vector_type(4)));
        return __builtin_reduce_or((f4)a!=(f4)b)==0;
    }
    words u=(words)a,v=(words)b;
    words diff=(u^v)&(words)(((u|v)&0x7fff)!=0);
    return __builtin_reduce_or(diff|(words)((u&0x7fff)>0x7c00))==0;
}

// gocc: Equal(x unsafe.Pointer, y unsafe.Pointer, bytes int, w int) int
long Equal(const uint8_t *x,const uint8_t *y,long bytes,long w) {
    for (long i=0;i<bytes;i+=16)
        if (!sameCodes(x+i,y+i,w)) return 0;
    return 1;
}
