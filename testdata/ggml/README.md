# GGML block interoperability

The fixture uses [GGML 1b7fc2e](https://github.com/ggml-org/ggml/tree/1b7fc2e968acd728a254926a97e673ce375e0942).
[reference.c](reference.c) calls the upstream `quantize_row_q4_0_ref`,
`quantize_row_q8_0_ref`, `dequantize_row_q4_0` and `dequantize_row_q8_0`
directly. It uses the upstream block structs and half conversions. No C
compiler or GGML checkout is needed to run normal Go tests.

To regenerate and check both directions on little-endian Linux with GCC,
Git and Go, run from the floats repository root.

```sh
git clone https://github.com/ggml-org/ggml.git /tmp/ggml
git -C /tmp/ggml checkout 1b7fc2e968acd728a254926a97e673ce375e0942
sh testdata/ggml/verify.sh /tmp/ggml
git diff --exit-code -- testdata/ggml/blocks.bin
```

The script compiles the pinned GGML source with contraction disabled, then
regenerates `blocks.bin`. The file contains 1,024 input float32 values,
32 Q4_0 blocks, 32 Q8_0 blocks and the two corresponding float32 decoded
rows in that order. It has no header. Cases include signed zero, constants,
opposite equal peaks, split nibbles, rounding ties and adjacent values,
clipping, binary16 midpoint, underflow and overflow cases, and seeded
random values. Nonfinite inputs and overflowing reciprocals are excluded
because upstream float-to-integer conversion can be undefined.

`TestGGML` borrows the reference blocks at unaligned addresses and compares
each decoded value and every encoded byte. Only NaN payloads from zero
times an infinite scale are ignored. The script also sends both Go-encoded
rows back to the C decoders and compares the result byte for byte. It runs
this check with native dispatch and with `-tags noasm`.

## Which encoder defines the bytes?

GGML's CPU Q4_0 encoder calls the reference function. The Q8_0 reference
uses `roundf` (halfway away from zero), while the pinned [x86 AVX](https://github.com/ggml-org/ggml/blob/1b7fc2e968acd728a254926a97e673ce375e0942/src/ggml-cpu/arch/x86/quants.c#L302)
and [ARM NEON](https://github.com/ggml-org/ggml/blob/1b7fc2e968acd728a254926a97e673ce375e0942/src/ggml-cpu/arch/arm/quants.c#L43)
kernels round to nearest even. The x86 implementation also divides 127
by the peak directly. The following cases were checked against the pinned
AVX2 and reference implementations. Both encodings decode with the same
block layout. Floats follows the reference.

| Q8_0 peak | Input | Reference code | AVX2 code |
| ---: | ---: | ---: | ---: |
| 127 | ±0.5 | ±1 | 0 |
| 11 | `0x1.0a1428p-3` | 1 | 2 |
