// Benchmark only. Feed the 256 LMFP8 reconstruction values on stdin.
// Compare the reduction kernels with identical rows and float32 queries.
// Exclude Go dispatch, scale multiplication and final cosine division.
#include "../../../csrc/lmsearch_wide_amd64.c"
#include "../../../csrc/lmsearch_vbmi_amd64.c"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { n=1536, rows=8, repeats=10000, samples=41 };
static uint8_t data[rows][n], planes[512];
static float q[n],book[256];

// Match the single float32 dot accumulator and float64 cosine accumulators.
__attribute__((noinline)) static void int8Score(double *out,const uint8_t *x,const float *query,long size,int cosine) {
    lmValues dot=0;
    lmSums xy=0,xx=0,yy=0;
    for (long i=0;i<size;i+=16) {
        __m128i codes=_mm_loadu_si128((const __m128i*)(x+i));
        lmValues a=_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(codes));
        lmValues b=_mm512_loadu_ps(query+i);
        if (!cosine) dot+=a*b;
        else {
            lmSums u=__builtin_convertvector(a,lmSums),v=__builtin_convertvector(b,lmSums);
            xy+=u*v;
            xx+=u*u;
            yy+=v*v;
        }
    }
    if (!cosine) xy=__builtin_convertvector(dot,lmSums);
    out[0]=lmTotal(&xy);
    out[1]=lmTotal(&xx);
    out[2]=lmTotal(&yy);
}

static int compare(const void *a,const void *b) {
    double x=*(const double*)a,y=*(const double*)b;
    return (x>y)-(x<y);
}

int main(void) {
    for (int i=0;i<256;i++) if (scanf("%f",&book[i])!=1) return 1;
    for (int i=0;i<512;i++) planes[i]=((uint8_t*)book)[i/128+4*(i%128)];
    srand(42);
    for (int i=0;i<n;i++) {
        q[i]=rand()*0x1p-30f-1;
        for (int j=0;j<rows;j++) data[j][i]=rand();
    }
    double ns[6][samples],checks[6];
    const char *names[]={"INT8","LMFP8 wide","LMFP8 VBMI"};
    for (int s=0;s<samples;s++) {
        for (int k=0;k<6;k++) {
            int m=(s+k)%6,op=m<3?0:2;
            double total=0,out[3];
            clock_t start=clock();
            for (int j=0;j<repeats;j++) {
                const uint8_t *x=data[j%rows];
                switch (m%3) {
                    case 0: int8Score(out,x,q,n,op); break;
                    case 1: lmSearch8Wide(out,x,(const uint8_t*)q,book,n,op); break;
                    case 2: lmSearch8VBMI(out,x,q,planes,n,op); break;
                }
                total+=out[0]+out[1]+out[2];
            }
            ns[m][s]=(clock()-start)*1e9/CLOCKS_PER_SEC/repeats;
            checks[m]=total;
        }
        assert(checks[1]==checks[2] && checks[4]==checks[5]);
    }
    for (int i=0;i<6;i++) {
        qsort(ns[i],samples,sizeof(double),compare);
        printf("%s %-10s %.1f ns (%.1f to %.1f) checksum %g\n",i<3?"Dot32":"Cosine32",
            names[i%3],ns[i][20],ns[i][10],ns[i][30],checks[i]);
    }
}
