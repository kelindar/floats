//go:build !noasm

package floats

import "unsafe"

func lmWideDecode(dst, x, book unsafe.Pointer, n int, scale float32, w int) bool { return false }
func lmWideSearch(dst, x, y, book unsafe.Pointer, n, w, op int) bool             { return false }
