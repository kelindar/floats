#include <assert.h>
#ifdef LMENCODE_WIDE
#include "../../csrc/lmencode_wide_amd64.c"
#else
#include "../../csrc/lmencode.c"
#endif

int main(void) {
    float src[16]={1,-1};
    uint8_t dst[16];
#ifdef LMENCODE_WIDE
    // Use ties at ±1 to exercise both signs in the two cut tables.
    float cuts[128];
    for (int i=0;i<15;i++) cuts[i]=(i-7)*0.25f;
    lmEncodeWide(dst,src,cuts,16,1,4);
    assert(dst[0]==0x3b && dst[7]==0x77);
    for (int i=0;i<128;i++) cuts[i]=i/56.f;
    lmEncodeWide(dst,src,cuts,16,1,8);
    assert(dst[0]==183 && dst[1]==71 && dst[15]==127);
#else
    uint32_t bins[320]={0};
    bins[0]=8u<<24;
    bins[3]=bins[4]=11u<<24;
    lmEncodeSIMD(dst,src,bins,16,1,4);
    assert(dst[0]==0x4b && dst[7]==0x77);
    bins[0]=128u<<24;
    bins[63]=bins[64]=183u<<24;
    lmEncodeSIMD(dst,src,bins,16,1,8);
    assert(dst[0]==183 && dst[1]==72 && dst[15]==127);
    double sums[8];
    src[8]=-3;
    assert(lmStatsSIMD(src,sums,16)==3);
    assert(sums[0]==10 && sums[1]==1 && sums[2]==0);
#endif
}
