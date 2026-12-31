// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

//go:build (amd64 || arm64) && !noasm

package floats

import (
	"math"
	"unsafe"

	"github.com/kelindar/floats/internal/ggml"
	"github.com/kelindar/floats/internal/qsimd"
)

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

func (b qBlocks) reduce(y []byte, query []float32, w, op int) (float64, float64, float64) {
	n := b.checkReduction(y, query, w, op)
	if n == 0 {
		return 0, 0, 0
	}
	x := b.data
	if !vector {
		return ggml.Reduce(x, y, query, w, op)
	}
	var sums [3]float64
	other := unsafe.Pointer(unsafe.SliceData(y))
	if op <= ggml.Cosine32 {
		other = unsafe.Pointer(&query[0])
	}
	out, src := unsafe.Pointer(&sums), unsafe.Pointer(&x[0])
	if qUseProd(op) {
		qReduceFast(out, src, other, n, w, op)
	} else {
		qsimd.Reduce(out, src, other, n, w, op)
	}

	// Nonfinite scales require per-element IEEE arithmetic (e.g. Inf * 0).
	// Even a maximum-length vector of finite float32s cannot overflow this sum.
	if math.Float64bits(sums[0]+sums[1]+sums[2])>>52&2047 == 2047 {
		return ggml.Reduce(x, y, query, w, op)
	}
	return sums[0], sums[1], sums[2]
}

// The kernel reads qBlocks as a single Go byte slice per row.
func qBatchVector[V Q4 | Q8](dst []float32, rows []V, query []float32, w int, inv float64) int {
	if !vector || len(rows) == 0 {
		return 0
	}
	if qBatchNative(unsafe.Pointer(&dst[0]), unsafe.Pointer(&rows[0]), unsafe.Pointer(&query[0]), len(query)/QBlockSize, len(rows), w, inv) != 0 {
		return len(rows)
	}
	return 0
}

func pairStride[V Vector](v V) int {
	switch any(v).(type) {
	case FP4:
		return 16
	case FP8:
		return 32
	case FP16:
		return 64
	case FP32:
		return 128
	case Q4:
		return 18
	default:
		return 34
	}
}

func pairVector[X, Y Vector](x X, y Y, n, op int) (int, float64, float64, float64) {
	if !vector || n < QBlockSize {
		return 0, 0, 0, 0
	}
	blocks := n / QBlockSize
	var sums [3]float64
	out := unsafe.Pointer(&sums[0])
	a, b := unsafe.Pointer(&x.Bytes()[0]), unsafe.Pointer(&y.Bytes()[0])
	if op == ggml.Distance {
		distanceNative(out, a, b, blocks, pairStride(x), pairStride(y))
	} else {
		pairNative(out, a, b, blocks, pairStride(x), pairStride(y))
	}
	return blocks * QBlockSize, sums[0], sums[1], sums[2]
}

func distanceQueryVector[X Vector](x X, q []float32) (int, float64) {
	if !vector || len(q) < QBlockSize {
		return 0, 0
	}
	blocks := len(q) / QBlockSize
	var sum float64
	distanceNative(unsafe.Pointer(&sum), unsafe.Pointer(&x.Bytes()[0]), unsafe.Pointer(&q[0]), blocks, pairStride(x), 4*QBlockSize)
	return blocks * QBlockSize, sum
}
