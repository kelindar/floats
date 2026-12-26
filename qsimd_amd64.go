//go:build !noasm

package floats

import "unsafe"

func qEncodeNative(dst, x unsafe.Pointer, n, w int) int {
	if dotProd {
		return qEncodeSIMDWide(dst, x, n, w)
	}
	return qEncodeSIMD(dst, x, n, w)
}
func qDecodeNative(dst, x unsafe.Pointer, n, w int) {
	if dotProd {
		qDecodeSIMDWide(dst, x, n, w)
		return
	}
	qDecodeSIMD(dst, x, n, w)
}
func qReduceNative(out, x, y unsafe.Pointer, n, w, op int) {
	if dotProd {
		qReduceSIMDWide(out, x, y, n, w, op)
		return
	}
	qReduceSIMD(out, x, y, n, w, op)
}
func qBatchNative(dst, rows, q unsafe.Pointer, n, count, w int) int {
	if dotProd {
		if count >= 32 && n <= qBatchMax/QBlockSize {
			return qBatchPrepared(dst, rows, q, count, w)
		}
		return qBatchSIMDWide(dst, rows, q, count, w, nil)
	}
	return qBatchSIMD(dst, rows, q, count, w, nil)
}

// Keep the widened query on the stack and leave room for the row in L1.
const qBatchMax = 3072

func qBatchPrepared(dst, rows, q unsafe.Pointer, count, w int) int {
	// Avoid a split cache-line load on every 512-bit memory operand.
	var scratch [qBatchMax + 7]float64
	p := unsafe.Pointer(&scratch[0])
	p = unsafe.Add(p, -uintptr(p)&63)
	return qBatchSIMDWide(dst, rows, q, count, w, p)
}
