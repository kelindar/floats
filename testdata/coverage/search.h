// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

#include <assert.h>
#include <math.h>
#ifdef PACKED
#define DOTNORM dotNormSIMD
#define COSINE cosine32SIMD
#else
#define DOTNORM dotNormWide
#define COSINE cosine32Wide
#endif

static void checkSearch(void) {
    uint8_t data[128];
    float q[64];
    double sums[3];
    for (int i=0;i<64;i++) q[i]=2;
    for (int w=4;w<=16;w*=2) {
        if (w==16) {
            _Float16 h=1;
            for(int i=0;i<64;i++) __builtin_memcpy(data+i*2,&h,2);
        } else __builtin_memset(data,w==4 ? 0x22 : 0x38,sizeof(data));
        DOTNORM(sums,data,q,2,w);
        assert(sums[0]==128 && sums[1]==64);
        COSINE(sums,data,q,2,w);
        assert(sums[0]==128 && sums[1]==64 && sums[2]==256);
        q[62]=0x1p-110f;
        DOTNORM(sums,data,q,2,w);
        assert(sums[0]==126 && sums[1]==64);
        q[62]=0x1p100f;
        DOTNORM(sums,data,q,2,w);
        assert(sums[0]==0x1p100 && sums[1]==64);
        COSINE(sums,data,q,2,w);
        assert(sums[0]==0x1p100 && sums[1]==64 && sums[2]==0x1p200);
        q[62]=2;
    }
    data[31]=0xff;
    COSINE(sums,data,q,2,8);
    assert(isnan(sums[0]) && isnan(sums[1]));
    DOTNORM(sums,data,q,2,8);
    assert(isnan(sums[0]) && isnan(sums[1]));
}
