#include <assert.h>
#ifdef LMENCODE_WIDE
#include "../../csrc/lmencode_wide_amd64.c"
#define encode lmEncodeWide
#else
#include "../../csrc/lmencode.c"
#define encode lmEncodeSIMD
#endif

int main(void) {
    float src[16]={1,-1};
    uint32_t bins[320]={0};
    uint8_t dst[16];
    bins[0]=8u<<24;
    bins[3]=bins[4]=11u<<24;
    encode(dst,src,bins,16,1,4);
    assert(dst[0]==0x4b && dst[7]==0x77);
    bins[0]=128u<<24;
    bins[63]=bins[64]=183u<<24;
    encode(dst,src,bins,16,1,8);
    assert(dst[0]==183 && dst[1]==72 && dst[15]==127);
#ifndef LMENCODE_WIDE
    double sums[8];
    src[8]=-3;
    assert(lmStatsSIMD(src,sums,16)==3);
    assert(sums[0]==10 && sums[1]==1 && sums[2]==0);
#endif
}
