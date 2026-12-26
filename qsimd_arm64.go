// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

//go:build !noasm

package floats

import (
	"unsafe"

	"github.com/kelindar/floats/internal/ggml"
	"github.com/kelindar/floats/internal/qsimd"
)

func qEncodeNative(dst, x unsafe.Pointer, n, w int) {
	qsimd.Encode(dst, x, n, w)
}
func qDecodeNative(dst, x unsafe.Pointer, n, w int) {
	qsimd.Decode(dst, x, n, w)
}

func qUseProd(op int) bool                               { return op >= ggml.Dot && dotProd }
func qReduceFast(out, x, y unsafe.Pointer, n, w, op int) { qsimd.ReduceProd(out, x, y, n, w, op) }

func qBatchNative(dst, rows, q unsafe.Pointer, n, count, w int, inv float64) int {
	return qsimd.Batch(dst, rows, q, count, w, nil, inv)
}

func qConvertNative(dst, x unsafe.Pointer, n, dw, sw int) {
	qsimd.Convert(dst, x, n, dw, sw)
}
func pairNative(out, x, y unsafe.Pointer, n, sx, sy int) {
	qsimd.Pair(out, x, y, n, sx, sy)
}

func distanceNative(out, x, y unsafe.Pointer, n, sx, sy int) {
	qsimd.Distance(out, x, y, n, sx, sy)
}
