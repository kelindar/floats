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
		return qBatchSIMDWide(dst, rows, q, n, count, w)
	}
	return qBatchSIMD(dst, rows, q, n, count, w)
}
