//go:build !noasm

package floats

import "unsafe"

func lmEncodeNative(dst, src, table unsafe.Pointer, n int, scale float32, w int) int {
	lmEncodeSIMD(dst, src, table, n, scale, w)
	return n
}
