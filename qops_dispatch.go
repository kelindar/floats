// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

//go:build (amd64 || arm64) && !noasm

package floats

import (
	"math"
	"unsafe"
)

//go:generate go run github.com/kelindar/gocc/cmd/gocc@v0.4.0 csrc/qops.c -s _amd64 -a amd64 -p floats -O3 -m avx2,f16c --compiler-option=-fno-fast-math,-Wno-psabi,-ffp-contract=off,-fno-unroll-loops
//go:generate go run github.com/kelindar/gocc/cmd/gocc@v0.4.0 csrc/qops.c -s _arm64 -a arm64 -p floats -O3 --compiler-option=-fno-fast-math,-ffp-contract=off,-fno-unroll-loops
//go:generate gofmt -w qops_amd64.go qops_arm64.go

func (x qBlocks) scale(factor float32, w int) {
	// When both operands are NaNs, preserve Go’s payload selection.
	if !vector || math.IsNaN(float64(factor)) {
		x.scaleGo(factor, w)
		return
	}
	stride := 2 + 4*w
	qScaleSIMD(unsafe.Pointer(unsafe.SliceData(x.data)), x.blocks(w), stride, factor)
}

func (x qBlocks) axpyInto(dst []float32, alpha float32, w int) {
	if !vector {
		x.axpyGo(dst, alpha, w)
		return
	}
	qAxpySIMD(unsafe.Pointer(unsafe.SliceData(dst)), unsafe.Pointer(unsafe.SliceData(x.data)), len(dst)/32, w, alpha)
}

func (x qBlocks) normalizeInto(dst []float32, inv float64, w int) {
	if !vector {
		x.normalizeGo(dst, inv, w)
		return
	}
	qNormalizeSIMD(unsafe.Pointer(&dst[0]), unsafe.Pointer(&x.data[0]), len(dst)/32, w, inv)
}

func (x qBlocks) sum(w int) float32 {
	if vector {
		v := qSumSIMD(unsafe.Pointer(unsafe.SliceData(x.data)), x.blocks(w), w)
		// A NaN asks for elementwise accumulation of an exceptional block.
		if !math.IsNaN(v) {
			return float32(v)
		}
	}
	return x.sumGo(w)
}

func (x qBlocks) extrema(w int) (float32, float32) {
	var out [2]float32
	if vector && qExtremaSIMD(unsafe.Pointer(&out), unsafe.Pointer(&x.data[0]), x.blocks(w), w) != 0 {
		return out[0], out[1]
	}
	return x.extremaGo(w)
}
