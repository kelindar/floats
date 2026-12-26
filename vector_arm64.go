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

func packedBatchNative(out, rows, query unsafe.Pointer, n int) {
	packedBatchSIMD(out, rows, query, n)
}

func packedCosineNative(out, x, y unsafe.Pointer, n int) {
	if dotProd {
		packedCosineProd(out, x, y, n)
		return
	}
	packedCosineSIMD(out, x, y, n)
}

func flatWide(x, y unsafe.Pointer, n, w, query int) (float32, bool) { return 0, false }

func mxBatchNative(out, rows, scales, query unsafe.Pointer, n, w int) {
	mxBatchSIMD(out, rows, scales, query, n, w)
}

func flatBatchNative(out, rows, query unsafe.Pointer, n, w int) {
	flatBatchSIMD(out, rows, query, n, w)
}

func searchWide(out, x, sx, y unsafe.Pointer, blocks, w int, cosine bool) bool { return false }

func mxQuantizeNative(dst, scales, src unsafe.Pointer, blocks, w int) {
	mxQuantizeSIMD(dst, scales, src, blocks, w)
}

func mxDecodeNative(dst, x, sx unsafe.Pointer, blocks, w int) {
	mxDequantizeSIMD(dst, x, sx, blocks, w)
}

func compactDistanceNative(x, sx, y, sy unsafe.Pointer, groups, w int) float64 {
	return compactDistanceSIMD(x, sx, y, sy, groups, w)
}
