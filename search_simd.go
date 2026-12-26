// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

//go:build (amd64 || arm64) && !noasm

package floats

import (
	"unsafe"

	"github.com/kelindar/floats/internal/fpsimd"
)

func searchVector(data []byte, y []float32, w int, cosine bool) (int, float64, float64, float64) {
	var sums [3]float64
	blocks := len(y) / 32
	if !vector || blocks == 0 {
		return 0, 0, 0, 0
	}
	out := unsafe.Pointer(&sums)
	a, b := unsafe.Pointer(&data[0]), unsafe.Pointer(&y[0])
	if !searchWide(out, a, b, blocks, w, cosine) {
		if cosine {
			fpsimd.Cosine32(out, a, b, blocks, w)
		} else {
			fpsimd.DotNorm(out, a, b, blocks, w)
		}
	}
	return blocks * 32, sums[0], sums[1], sums[2]
}
