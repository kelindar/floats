//go:build !noasm

package floats

import "unsafe"

func qEncodeNative(dst, x unsafe.Pointer, n, w int) {
	qEncodeSIMD(dst, x, n, w)
}
func qDecodeNative(dst, x unsafe.Pointer, n, w int) {
	qDecodeSIMD(dst, x, n, w)
}
func qReduceNative(out, x, y unsafe.Pointer, n, w, op int) {
	if op >= qDot && dotProd {
		qReduceProd(out, x, y, n, w, op)
		return
	}
	qReduceSIMD(out, x, y, n, w, op)
}
func qBatchNative(dst, rows, q unsafe.Pointer, n, count, w int) int {
	return qBatchSIMD(dst, rows, q, count, w, nil)
}

func qConvertNative(dst, x unsafe.Pointer, n, dw, sw int) {
	qConvertSIMD(dst, x, n, dw, sw)
}
