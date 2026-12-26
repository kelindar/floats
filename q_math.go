// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

package floats

import (
	"bytes"
	"math"

	"github.com/kelindar/floats/internal/ggml"
)

func (x qBlocks) checkReduction(y []byte, q []float32, w, op int) int {
	n := x.blocks(w)
	if op <= ggml.Cosine32 {
		if len(q) != n*QBlockSize {
			panic("floats: unequal lengths")
		}
	} else if op >= ggml.Cross {
		if n != len(y)/34 {
			panic("floats: unequal lengths")
		}
	} else if op != ggml.Norm && len(y) != len(x.data) {
		panic("floats: unequal lengths")
	}
	return n
}

func (x qBlocks) norm(w int) float64 {
	_, n, _ := x.reduce(nil, nil, w, ggml.Norm)
	return math.Sqrt(n)
}

func (x qBlocks) normalize(dst []float32, w int) {
	n := x.blocks(w) * QBlockSize
	if len(dst) < n {
		panic("floats: short destination")
	}
	length := x.norm(w)
	if length == 0 {
		clear(dst[:n])
		return
	}
	x.normalizeInto(dst[:n], 1/length, w)
}

func (x qBlocks) normalizeGo(dst []float32, inv float64, w int) {
	x.decode(dst, w)
	for i, v := range dst {
		dst[i] = float32(float64(v) * inv)
	}
}

func (x qBlocks) equal(y []byte, w int) bool {
	if len(x.data) != len(y) {
		return false
	}

	// Matching payloads with finite scales are equal. Nonfinite scales
	// still need numeric comparison because Inf times zero is NaN.
	if bytes.Equal(x.data, y) {
		for b := x.data; len(b) > 0; b = b[2+4*w:] {
			if b[1]&0x7c == 0x7c {
				return ggml.Equal(x.data, y, w)
			}
		}
		return true
	}
	return ggml.Equal(x.data, y, w)
}

func (x qBlocks) minMax(w int) (float32, float32) {
	if len(x.data) == 0 {
		panic("floats: empty input")
	}
	return x.extrema(w)
}

func (x qBlocks) axpy(dst []float32, alpha float32, w int) {
	if len(dst) != x.blocks(w)*QBlockSize {
		panic("floats: unequal lengths")
	}
	x.axpyInto(dst, alpha, w)
}
