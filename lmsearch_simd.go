//go:build (amd64 || arm64) && !noasm

package floats

import (
	"math"
	"unsafe"
)

//go:generate go run github.com/kelindar/gocc/cmd/gocc@v0.4.0 csrc/lmsearch.c -s _amd64 -a amd64 -p floats -O3 -m avx2,f16c --compiler-option=-fno-fast-math
//go:generate go run github.com/kelindar/gocc/cmd/gocc@v0.4.0 csrc/lmsearch.c -s _arm64 -a arm64 -p floats -O3 --compiler-option=-fno-fast-math
//go:generate go run github.com/kelindar/gocc/cmd/gocc@v0.4.0 csrc/lmsearch_wide_amd64.c -p floats -a amd64 -O3 -m avx2,f16c,fma,avx512f,avx512bw,avx512vnni --compiler-option=-fno-fast-math,-mprefer-vector-width=512
//go:generate go run github.com/kelindar/gocc/cmd/gocc@v0.4.0 csrc/lmsearch_vbmi_amd64.c -p floats -a amd64 -O3 -m avx2,f16c,fma,avx512f,avx512bw,avx512vnni,avx512vbmi --compiler-option=-fno-fast-math,-mprefer-vector-width=512
//go:generate gofmt -w lmsearch_amd64.go lmsearch_arm64.go lmsearch_wide_amd64.go lmsearch_vbmi_amd64.go

func lmDecodeVector(dst []float32, data []byte, book []float32, scale float32, w int) int {
	n := len(dst) &^ 15
	if !vector || n == 0 {
		return 0
	}
	d, x, t := unsafe.Pointer(&dst[0]), unsafe.Pointer(&data[0]), unsafe.Pointer(&book[0])
	if !lmWideDecode(d, x, t, n, scale, w) {
		lmDecodeSIMD(d, x, t, n, scale, w)
	}
	return n
}

func lmSearchVector(out *[3]float64, x, y []byte, q, book []float32, n, w, op int) int {
	n &^= 15
	if !vector || n == 0 {
		return 0
	}
	dst, a, b, t := unsafe.Pointer(out), unsafe.Pointer(&x[0]), unsafe.Pointer(unsafe.SliceData(y)), unsafe.Pointer(&book[0])
	if op <= lmCosine32 {
		b = unsafe.Pointer(&q[0])
	}
	if !lmWideSearch(dst, a, b, t, n, w, op) {
		if w == 4 {
			lmSearch4SIMD(dst, a, b, t, n, op)
		} else {
			lmSearch8SIMD(dst, a, b, t, n, op)
		}
	}
	// Retry a float32 query reduction in float64 if a lane overflowed
	// before applying the scale or cancelling with another product.
	if op == lmDot32 && !(math.Abs(out[0]) <= math.MaxFloat64) {
		out[0] = 0
		return 0
	}
	return n
}
