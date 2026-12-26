//go:build (amd64 || arm64) && !noasm

package floats

import "unsafe"

func searchVector(data []byte, scales []E8M0, y []float32, w int, cosine bool) (int, float64, float64, float64) {
	var sums [3]float64
	blocks := len(y) / MXBlockSize
	if !vector || blocks == 0 {
		return 0, 0, 0, 0
	}
	out := unsafe.Pointer(&sums)
	a, s, b := unsafe.Pointer(&data[0]), unsafe.Pointer(unsafe.SliceData(scales)), unsafe.Pointer(&y[0])
	if !searchWide(out, a, s, b, blocks, w, cosine) {
		if cosine {
			cosine32SIMD(out, a, s, b, blocks, w)
		} else {
			dotNormSIMD(out, a, s, b, blocks, w)
		}
	}
	return blocks * MXBlockSize, sums[0], sums[1], sums[2]
}
