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

func packedBatchNative(out, rows, query unsafe.Pointer, n int) {
	if dotProd {
		packedBatchWide(out, rows, query, n)
		return
	}
	packedBatchSIMD(out, rows, query, n)
}

func packedCosineNative(out, x, y unsafe.Pointer, n int) {
	if dotProd && n%128 == 0 {
		packedCosineWide(out, x, y, n)
		return
	}
	packedCosineSIMD(out, x, y, n)
}

func flatWide(x, y unsafe.Pointer, n, w, query int) (float32, bool) {
	if dotProd {
		return flatDotWide(x, y, n, w, query), true
	}
	return 0, false
}

func mxBatchNative(out, rows, scales, query unsafe.Pointer, n, w int) {
	if dotProd {
		mxBatchWide(out, rows, scales, query, n, w)
		return
	}
	mxBatchSIMD(out, rows, scales, query, n, w)
}

func flatBatchNative(out, rows, query unsafe.Pointer, n, w int) {
	if dotProd {
		flatBatchWide(out, rows, query, n, w)
		return
	}
	flatBatchSIMD(out, rows, query, n, w)
}

func searchWide(out, x, sx, y unsafe.Pointer, blocks, w int, cosine bool) bool {
	if !dotProd {
		return false
	}
	if cosine {
		cosine32Wide(out, x, sx, y, blocks, w)
	} else {
		dotNormWide(out, x, sx, y, blocks, w)
	}
	return true
}

func mxQuantizeNative(dst, scales, src unsafe.Pointer, blocks, w int) {
	if dotProd {
		mxQuantizeWide(dst, scales, src, blocks, w)
		return
	}
	mxQuantizeSIMD(dst, scales, src, blocks, w)
}

func mxDecodeNative(dst, x, sx unsafe.Pointer, blocks, w int) {
	if dotProd {
		mxDecodeWide(dst, x, sx, blocks, w)
		return
	}
	mxDequantizeSIMD(dst, x, sx, blocks, w)
}

func compactDistanceNative(x, sx, y, sy unsafe.Pointer, groups, w int) float64 {
	if sx != nil && dotProd {
		return mxDistanceWide(x, sx, y, sy, groups/4, w)
	}
	return compactDistanceSIMD(x, sx, y, sy, groups, w)
}
