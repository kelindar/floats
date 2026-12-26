// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

#include <assert.h>
#include "../../internal/fpsimd/csrc/equal.c"

int main(void) {
    uint8_t x[64]={0}, y[64]={0};
    for (int w=4;w<=16;w*=2) {
        assert(Equal(x,y,64,w));
        y[63]=0x80;
        assert(Equal(x,y,64,w));
        y[63]=1;
        assert(!Equal(x,y,64,w));
        y[63]=0;
    }
}
