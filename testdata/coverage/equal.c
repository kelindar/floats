// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

#include <assert.h>
#include "../../internal/fpsimd/csrc/equal.c"
#include "../../internal/fpsimd/csrc/float32.c"

int main(void) {
    float a[8]={3,-4},b[8]={2},out[2];
    double sums[3];
    double want[]={6,6,6,17,-1,25};
    for (int op=0;op<6;op++) {
        Reduce32(sums,a,b,8,op);
        assert(sums[0]==want[op]);
    }
    Scale32(b,a,8,2);
    Axpy32(b,a,8,-1);
    Extrema32(out,b,8);
    assert(out[0]==-4 && out[1]==3);
    uint8_t x[64]={0}, y[64]={0};
    for (int w=4;w<=32;w*=2) {
        assert(Equal(x,y,64,w));
        y[63]=0x80;
        assert(Equal(x,y,64,w));
        y[63]=1;
        assert(!Equal(x,y,64,w));
        y[63]=0;
    }
}
