// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

// Widen before multiplying so even subnormal and maximum finite
// components contribute to the norm. op matches the Go FP32 reduction.
INLINE void reduce32(double *out,const float *x,const float *y,long n,int op) {
    wide8 d=0,xx=0,yy=0;
    for (long i=0;i<n;i+=8) {
        wide8 a=__builtin_convertvector(read8(x+i),wide8);
        if (op==4) d+=a;
        else if (op==5) d+=a*a;
        else {
            wide8 b=__builtin_convertvector(read8(y+i),wide8);
            if (op==3) d+=(a-b)*(a-b);
            else d+=a*b;
            if (op==1 || op==2) xx+=a*a;
            if (op==2) yy+=b*b;
        }
    }
    out[0]=totalWide(&d);
    out[1]=totalWide(&xx);
    out[2]=totalWide(&yy);
}

INLINE void dispatch32(double *out,const float *x,const float *y,long n,long op) {
    if (op==0) reduce32(out,x,y,n,0);
    else if (op==1) reduce32(out,x,y,n,1);
    else if (op==2) reduce32(out,x,y,n,2);
    else if (op==3) reduce32(out,x,y,n,3);
    else if (op==4) reduce32(out,x,y,n,4);
    else reduce32(out,x,y,n,5);
}
