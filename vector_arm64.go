// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

//go:build !noasm

package floats

import (
	"unsafe"

	"github.com/kelindar/floats/internal/fpsimd"
	"golang.org/x/sys/cpu"
)

// Go's arm64 baseline includes Advanced SIMD and half-precision conversion.
const vector = true

var dotProd = cpu.ARM64.HasASIMDDP

func packedDot32Native(x, y unsafe.Pointer, n int) float32 {
	return fpsimd.PackedDot32(x, y, n)
}

func packedBatchNative(out, rows, query unsafe.Pointer, n int) {
	fpsimd.PackedBatch(out, rows, query, n)
}

func packedCosineNative(out, x, y unsafe.Pointer, n int) {
	if dotProd {
		fpsimd.PackedCosineProd(out, x, y, n)
		return
	}
	fpsimd.PackedCosine(out, x, y, n)
}

func flatWide(x, y unsafe.Pointer, n, w, query int) (float32, bool) { return 0, false }

func flatBatchNative(out, rows, query unsafe.Pointer, n, w int) {
	fpsimd.FlatBatch(out, rows, query, n, w)
}

func searchWide(out, x, y unsafe.Pointer, blocks, w int, cosine bool) bool { return false }

func encodeHalf(d, s unsafe.Pointer, n int) int {
	n &^= 7
	fpsimd.Encode16(d, s, n)
	return n
}

func decodeHalf(d, s unsafe.Pointer, n int) int {
	n &^= 7
	fpsimd.Decode16(d, s, n)
	return n
}

func cosineHalf(dst []float32, rows []FP16, q []float32, inv float64) { cosineFlat(dst, rows, q, inv) }

func encodeByte(d, s unsafe.Pointer, n int)   { fpsimd.Encode8(d, s, n) }
func encodePacked(d, s unsafe.Pointer, n int) { fpsimd.PackedEncode(d, s, n) }

func reduce32Native(out, x, y unsafe.Pointer, n, op int) {
	fpsimd.Reduce32(out, x, y, n, op)
}
