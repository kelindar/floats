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

func (x qBlocks) scale(factor float32, w int) {
	// When both operands are NaNs, preserve Go’s payload selection.
	if !vector || math.IsNaN(float64(factor)) {
		ggml.Scale(x.data, factor, w)
		return
	}
	stride := 2 + 4*w
	qsimd.Scale(unsafe.Pointer(unsafe.SliceData(x.data)), x.blocks(w), stride, factor)
}

func (x qBlocks) axpyInto(dst []float32, alpha float32, w int) {
	if !vector {
		ggml.Axpy(x.data, dst, alpha, w)
		return
	}
	qsimd.Axpy(unsafe.Pointer(unsafe.SliceData(dst)), unsafe.Pointer(unsafe.SliceData(x.data)), len(dst)/32, w, alpha)
}

func (x qBlocks) normalizeInto(dst []float32, inv float64, w int) {
	if !vector {
		x.normalizeGo(dst, inv, w)
		return
	}
	qsimd.Normalize(unsafe.Pointer(&dst[0]), unsafe.Pointer(&x.data[0]), len(dst)/32, w, inv)
}

func (x qBlocks) sum(w int) float32 {
	if vector {
		v := qsimd.Sum(unsafe.Pointer(unsafe.SliceData(x.data)), x.blocks(w), w)
		// A NaN asks for elementwise accumulation of an exceptional block.
		if !math.IsNaN(v) {
			return float32(v)
		}
	}
	return ggml.Sum(x.data, w)
}

func (x qBlocks) extrema(w int) (float32, float32) {
	var out [2]float32
	if vector && qsimd.Extrema(unsafe.Pointer(&out), unsafe.Pointer(&x.data[0]), x.blocks(w), w) != 0 {
		return out[0], out[1]
	}
	return ggml.Extrema(x.data, w)
}
