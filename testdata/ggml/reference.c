// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

// Build against the pinned GGML checkout only when regenerating the fixture.
#include "ggml-quants.h"
#include <float.h>
#include <math.h>
#include <stdio.h>

enum { blocks = 32, n = blocks * 32 };
static float x[blocks][32];
static block_q4_0 q4[blocks];
static block_q8_0 q8[blocks];

static void inputs(void) {
    // Signed zeros, constants, opposite equal peaks, split halves and half ties.
    for (int i = 0; i < 32; i++) {
        x[1][i] = i % 2 ? -0.f : 0.f;
        x[2][i] = 3.25f;
        x[3][i] = -3.25f;
        x[4][i] = (i % 16) - 7.5f;
        x[5][i] = -x[4][i];
        x[6][i] = i < 16 ? i - 8 : 23 - i;
        x[7][i] = i - 15.5f;
        x[8][i] = nextafterf(i - 15.5f, 0.f);
        x[9][i] = nextafterf(i - 15.5f, INFINITY);
    }
    x[4][3] = x[5][23] = 8;
    x[4][23] = x[5][3] = -8;
    for (int b = 7; b <= 9; b++) {
        x[b][0] = 127;
        x[b][31] = -127;
    }

    // FP16 midpoint, underflow, subnormal, largest finite scale and overflow.
    const float scales[] = {1.f + 0x1p-11f, 1.f + 0x3p-11f, 0x1p-25f, 0x1p-24f, 65504, 65520};
    for (int i = 0; i < 6; i++) {
        float d = scales[i];
        x[10 + i][0] = -8*d;
        x[10 + i][16] = 3.5f*d;
        x[16 + i][0] = 127*d;
        x[16 + i][16] = -2.5f*d;
    }
    x[22][15] = -FLT_MAX;
    x[23][7] = FLT_TRUE_MIN;
    // Fusing Q4's multiply and add, or using 127/peak in Q8,
    // would change the second code in these blocks.
    x[24][0] = -3;
    x[24][1] = -2.8125f;
    x[25][0] = 11;
    x[25][1] = 0x1.0a1428p-3f;

    uint32_t seed = 42;
    for (int b = 26; b < blocks; b++) {
        for (int i = 0; i < 32; i++) {
            seed = 1664525u * seed + 1013904223u;
            x[b][i] = ((int)(seed >> 8) - 8388608) * 0x1p-23f;
        }
    }
}

int main(int argc, char **argv) {
    inputs();
    if (argc == 1) {
        quantize_row_q4_0_ref(&x[0][0], q4, n);
        quantize_row_q8_0_ref(&x[0][0], q8, n);
    } else {
        // Decode bytes produced by floats using GGML itself.
        FILE *in = fopen(argv[1], "rb");
        if (!in || fread(q4, sizeof(q4), 1, in) != 1 ||
                fread(q8, sizeof(q8), 1, in) != 1 || fgetc(in) != EOF) return 1;
        fclose(in);
    }
    float y4[n], y8[n];
    dequantize_row_q4_0(q4, y4, n);
    dequantize_row_q8_0(q8, y8, n);
    return fwrite(x, sizeof(x), 1, stdout) != 1 ||
           fwrite(q4, sizeof(q4), 1, stdout) != 1 ||
           fwrite(q8, sizeof(q8), 1, stdout) != 1 ||
           fwrite(y4, sizeof(y4), 1, stdout) != 1 ||
           fwrite(y8, sizeof(y8), 1, stdout) != 1 || fflush(stdout) != 0;
}
