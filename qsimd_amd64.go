// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

//go:build !noasm

package floats

import (
	"unsafe"

	"github.com/kelindar/floats/internal/qsimd"
)

func qEncodeNative(dst, x unsafe.Pointer, n, w int) {
	if dotProd {
		qsimd.EncodeWide(dst, x, n, w)
		return
	}
	qsimd.Encode(dst, x, n, w)
}
func qDecodeNative(dst, x unsafe.Pointer, n, w int) {
	if dotProd {
		qsimd.DecodeWide(dst, x, n, w)
		return
	}
	qsimd.Decode(dst, x, n, w)
}

func qUseProd(op int) bool                               { return dotProd }
func qReduceFast(out, x, y unsafe.Pointer, n, w, op int) { qsimd.ReduceWide(out, x, y, n, w, op) }

func qBatchNative(dst, rows, q unsafe.Pointer, n, count, w int, inv float64) int {
	// CosineBatch already scored one row to compute the query norm.
	// Prepare the remaining rows starting at a batch size of 16.
	if n <= qBatchMax/QBlockSize && (count >= 32 || (inv != 0 && count >= 15)) {
		if n <= qBatchTiny/QBlockSize {
			return qBatchPrepared[[qBatchTiny + 7]float64](dst, rows, q, count, w, inv)
		}
		if n <= qBatchShort/QBlockSize {
			return qBatchPrepared[[qBatchShort + 7]float64](dst, rows, q, count, w, inv)
		}
		if n <= qBatchMedium/QBlockSize {
			return qBatchPrepared[[qBatchMedium + 7]float64](dst, rows, q, count, w, inv)
		}
		return qBatchPrepared[[qBatchMax + 7]float64](dst, rows, q, count, w, inv)
	}
	if dotProd {
		return qsimd.BatchWide(dst, rows, q, count, w, nil, inv)
	}
	return qsimd.Batch(dst, rows, q, count, w, nil, inv)
}

// Keep the widened query on the stack with a 32 KiB payload limit.
// Separate stack frames limit clearing. For example, a 768-element
// query needs 6 KiB and uses the 8 KiB frame instead of 24 KiB.
// Seven extra doubles allow rounding the base up to a 64-byte boundary.
const (
	qBatchTiny   = 512
	qBatchShort  = 1024
	qBatchMedium = 3072
	qBatchMax    = 4096
)

func qBatchPrepared[T interface {
	[qBatchTiny + 7]float64 | [qBatchShort + 7]float64 |
		[qBatchMedium + 7]float64 | [qBatchMax + 7]float64
}](dst, rows, q unsafe.Pointer, count, w int, inv float64) int {
	// Avoid a split cache-line load on every 512-bit memory operand.
	var scratch T
	p := unsafe.Pointer(&scratch[0])
	p = unsafe.Add(p, -uintptr(p)&63)
	if dotProd {
		return qsimd.BatchWide(dst, rows, q, count, w, p, inv)
	}
	return qsimd.Batch(dst, rows, q, count, w, p, inv)
}

func qConvertNative(dst, x unsafe.Pointer, n, dw, sw int) {
	if dotProd {
		qsimd.ConvertWide(dst, x, n, dw, sw)
		return
	}
	qsimd.Convert(dst, x, n, dw, sw)
}
func pairNative(out, x, y unsafe.Pointer, n, sx, sy int) {
	if dotProd {
		qsimd.PairWide(out, x, y, n, sx, sy)
		return
	}
	qsimd.Pair(out, x, y, n, sx, sy)
}

func distanceNative(out, x, y unsafe.Pointer, n, sx, sy int) {
	if dotProd {
		qsimd.DistanceWide(out, x, y, n, sx, sy)
		return
	}
	qsimd.Distance(out, x, y, n, sx, sy)
}
