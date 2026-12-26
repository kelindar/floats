//go:build (amd64 || arm64) && !noasm

package floats

import (
	"math"
	"unsafe"
)

//go:generate go run github.com/kelindar/gocc/cmd/gocc@v0.4.0 csrc/qkernel.c -s _amd64 -a amd64 -p floats -O3 -m avx2,f16c --compiler-option=-fno-fast-math,-Wno-psabi,-ffp-contract=off,-fno-unroll-loops
//go:generate go run github.com/kelindar/gocc/cmd/gocc@v0.4.0 csrc/qkernel.c -s _wide_amd64 --function-suffix Wide -a amd64 -p floats -O3 -m avx2,f16c,fma,avx512f,avx512bw,avx512vnni --compiler-option=-fno-fast-math,-ffp-contract=off,-fno-unroll-loops,-mprefer-vector-width=512
//go:generate go run github.com/kelindar/gocc/cmd/gocc@v0.4.0 csrc/qkernel.c -s _arm64 -a arm64 -p floats -O3 --compiler-option=-fno-fast-math,-ffp-contract=off,-fno-unroll-loops
//go:generate go run github.com/kelindar/gocc/cmd/gocc@v0.4.0 csrc/qkernel_dot_arm64.c -a arm64 -p floats -O3 --compiler-option=-fno-fast-math,-ffp-contract=off,-fno-unroll-loops,-march=armv8-a+dotprod
//go:generate gofmt -w qkernel_amd64.go qkernel_arm64.go qkernel_wide_amd64.go qkernel_dot_arm64.go

func qEncodeVector(dst []byte, src []float32, w int) bool {
	if !vector {
		return false
	}
	qEncodeNative(unsafe.Pointer(&dst[0]), unsafe.Pointer(&src[0]), len(src)/QBlockSize, w)
	return true
}

func qDecodeVector(dst []float32, src []byte, w int) bool {
	if !vector {
		return false
	}
	qDecodeNative(unsafe.Pointer(&dst[0]), unsafe.Pointer(&src[0]), len(dst)/QBlockSize, w)
	return true
}

func qReduceVector(x, y []byte, query []float32, w, op int) (float64, float64, float64) {
	if !vector {
		return qReduce(x, y, query, w, op)
	}
	var sums [3]float64
	other := unsafe.Pointer(unsafe.SliceData(y))
	if op <= qCosine32 {
		other = unsafe.Pointer(&query[0])
	}
	qReduceNative(unsafe.Pointer(&sums), unsafe.Pointer(&x[0]), other, len(x)/(w*4+2), w, op)

	// Nonfinite scales require per-element IEEE arithmetic (e.g. Inf * 0).
	// Even a maximum-length vector of finite float32s cannot overflow this sum.
	if math.Float64bits(sums[0]+sums[1]+sums[2])>>52&2047 == 2047 {
		return qReduce(x, y, query, w, op)
	}
	return sums[0], sums[1], sums[2]
}

// The kernel reads qBlocks as a single Go byte slice per row.
func qBatchVector[V Q4 | Q8](dst []float32, rows []V, query []float32, w int) bool {
	if len(rows) == 0 {
		return false
	}
	return qBatchNative(unsafe.Pointer(&dst[0]), unsafe.Pointer(&rows[0]), unsafe.Pointer(&query[0]), len(query)/QBlockSize, len(rows), w) != 0
}
