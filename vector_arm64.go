//go:build !noasm

package floats

import (
	"unsafe"

	"golang.org/x/sys/cpu"
)

// Go's arm64 baseline includes Advanced SIMD and half-precision conversion.
const vector = true

var dotProd = cpu.ARM64.HasASIMDDP

func mxDot32Native(x, sx, y unsafe.Pointer, blocks, w int) float32 {
	return mxDot32SIMD(x, sx, y, blocks, w)
}

func packedDot32Native(x, y unsafe.Pointer, n int) float32 {
	return packedDot32SIMD(x, y, n)
}
