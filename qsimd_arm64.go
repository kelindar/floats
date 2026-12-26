// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

//go:build !noasm

package floats

import "unsafe"

func qEncodeNative(dst, x unsafe.Pointer, n, w int) {
	qEncodeSIMD(dst, x, n, w)
}
func qDecodeNative(dst, x unsafe.Pointer, n, w int) {
	qDecodeSIMD(dst, x, n, w)
}

func qUseProd(op int) bool                               { return op >= qDot && dotProd }
func qReduceFast(out, x, y unsafe.Pointer, n, w, op int) { qReduceProd(out, x, y, n, w, op) }

func qBatchNative(dst, rows, q unsafe.Pointer, n, count, w int, inv float64) int {
	return qBatchSIMD(dst, rows, q, count, w, nil, inv)
}

func qConvertNative(dst, x unsafe.Pointer, n, dw, sw int) {
	qConvertSIMD(dst, x, n, dw, sw)
}
func pairNative(out, x, y unsafe.Pointer, n, sx, sy int) {
	pairSIMD(out, x, y, n, sx, sy)
}
