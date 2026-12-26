//go:build !noasm

package floats

import (
	"unsafe"

	"golang.org/x/sys/cpu"
)

var lmVBMI = cpu.X86.HasAVX512VBMI

func lmWideDecode(dst, x, book unsafe.Pointer, n int, scale float32, w int) bool {
	if !dotProd {
		return false
	}
	lmDecodeWide(dst, x, book, n, scale, w)
	return true
}

func lmWideSearch(dst, x, y, book unsafe.Pointer, n, w, op int) bool {
	if !dotProd {
		return false
	}
	if w == 4 {
		lmSearch4Wide(dst, x, y, book, n, op)
	} else if lmVBMI && op <= lmCosine32 && n%64 == 0 {
		lmMixed8VBMI(dst, x, y, unsafe.Pointer(&lmPlanes8[0]), n, op)
	} else {
		lmSearch8Wide(dst, x, y, book, n, op)
	}
	return true
}
