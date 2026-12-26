//go:build !noasm

package floats

import "unsafe"

func lmEncodeNative(dst, src, table unsafe.Pointer, n int, scale float32, w int) int {
	if dotProd && n >= 16 {
		n &^= 15
		if w == 8 {
			table = unsafe.Pointer(&lmCuts8[127])
		} else {
			table = unsafe.Pointer(&lmCuts4[0])
		}
		lmEncodeWide(dst, src, table, n, scale, w)
	} else {
		lmEncodeSIMD(dst, src, table, n, scale, w)
	}
	return n
}
