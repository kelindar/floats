// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

#include "qblocks.h"

// gocc: qReduceProd(out unsafe.Pointer, x unsafe.Pointer, y unsafe.Pointer, n int, w int, op int)
void qReduceProd(double *out,const uint8_t *x,const uint8_t *y,long n,long w,long op) {
    if (w==4) pairs(out,x,y,n,4,op);
    else pairs(out,x,y,n,8,op);
}
