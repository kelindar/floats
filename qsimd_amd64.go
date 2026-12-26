// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

//go:build !noasm

package floats

import "unsafe"

func qEncodeNative(dst, x unsafe.Pointer, n, w int) {
	if dotProd {
		qEncodeSIMDWide(dst, x, n, w)
		return
	}
	qEncodeSIMD(dst, x, n, w)
}
func qDecodeNative(dst, x unsafe.Pointer, n, w int) {
	if dotProd {
		qDecodeSIMDWide(dst, x, n, w)
		return
	}
	qDecodeSIMD(dst, x, n, w)
}

func qUseProd(op int) bool                               { return dotProd }
func qReduceFast(out, x, y unsafe.Pointer, n, w, op int) { qReduceSIMDWide(out, x, y, n, w, op) }

func qBatchNative(dst, rows, q unsafe.Pointer, n, count, w int, inv float64) int {
	if count >= 32 && n <= qBatchMax/QBlockSize {
		if n <= qBatchShort/QBlockSize {
			return qBatchPrepared[[qBatchShort + 7]float64](dst, rows, q, count, w, inv)
		}
		return qBatchPrepared[[qBatchMax + 7]float64](dst, rows, q, count, w, inv)
	}
	if dotProd {
		return qBatchSIMDWide(dst, rows, q, count, w, nil, inv)
	}
	return qBatchSIMD(dst, rows, q, count, w, nil, inv)
}

// Keep the widened query on the stack and leave room for the row in L1.
// Separate stack frames keep short queries from clearing 24 KiB per call.
// Seven extra doubles allow rounding the base up to a 64-byte boundary.
const (
	qBatchShort = 512
	qBatchMax   = 3072
)

func qBatchPrepared[T [qBatchShort + 7]float64 | [qBatchMax + 7]float64](dst, rows, q unsafe.Pointer, count, w int, inv float64) int {
	// Avoid a split cache-line load on every 512-bit memory operand.
	var scratch T
	p := unsafe.Pointer(&scratch[0])
	p = unsafe.Add(p, -uintptr(p)&63)
	if dotProd {
		return qBatchSIMDWide(dst, rows, q, count, w, p, inv)
	}
	return qBatchSIMD(dst, rows, q, count, w, p, inv)
}

func qConvertNative(dst, x unsafe.Pointer, n, dw, sw int) {
	if dotProd {
		qConvertSIMDWide(dst, x, n, dw, sw)
		return
	}
	qConvertSIMD(dst, x, n, dw, sw)
}
func pairNative(out, x, y unsafe.Pointer, n, sx, sy int) {
	if dotProd {
		pairSIMDWide(out, x, y, n, sx, sy)
		return
	}
	pairSIMD(out, x, y, n, sx, sy)
}
