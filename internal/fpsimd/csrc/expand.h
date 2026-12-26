// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

#include "../../csrc/lanes.h"

// Convert 16 E4M3FN codes to binary16 at 1/256 of the original value.
// Sign extension followed by a shift puts the sign in bit 15. Clear its
// duplicate at bit 14, then map magnitude 127 from 0x3f80 to NaN 0x7e00.
static inline __attribute__((always_inline)) halves16 expand8x16(const uint8_t *src) {
    typedef int8_t codes16 __attribute__((ext_vector_type(16)));
    typedef uint16_t bits16 __attribute__((ext_vector_type(16)));
    codes16 codes;
    __builtin_memcpy(&codes,src,16);
    bits16 x = __builtin_convertvector(codes,bits16);
    bits16 h = ((x<<7)&0xbfff) ^ (((x&127)==127)&0x4180);
    return (halves16)h;
}
