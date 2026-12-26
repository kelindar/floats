//go:build !noasm

package floats

import (
	"unsafe"

	"golang.org/x/sys/cpu"
)

var vector = cpu.X86.HasAVX2 && cpu.X86.HasF16C

var dotProd = cpu.X86.HasAVX512F && cpu.X86.HasAVX512BW && cpu.X86.HasAVX512VNNI && cpu.X86.HasFMA

func mxDot32Native(x, sx, y unsafe.Pointer, blocks, w int) float32 {
	if dotProd {
		return mxDot32Wide(x, sx, y, blocks, w)
	}
	return mxDot32SIMD(x, sx, y, blocks, w)
}

func packedDot32Native(x, y unsafe.Pointer, n int) float32 {
	if dotProd {
		return packedDot32Wide(x, y, n)
	}
	return packedDot32SIMD(x, y, n)
}
