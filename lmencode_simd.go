//go:build (amd64 || arm64) && !noasm

package floats

import "unsafe"

//go:generate go run github.com/kelindar/gocc/cmd/gocc@v0.4.0 csrc/lmencode.c -s _amd64 -a amd64 -p floats -O3 -m avx2,f16c --compiler-option=-fno-fast-math
//go:generate go run github.com/kelindar/gocc/cmd/gocc@v0.4.0 csrc/lmencode.c -s _arm64 -a arm64 -p floats -O3 --compiler-option=-fno-fast-math
//go:generate go run github.com/kelindar/gocc/cmd/gocc@v0.4.0 csrc/lmencode_wide_amd64.c -p floats -a amd64 -O3 -m avx2,f16c,fma,avx512f,avx512bw,avx512vnni --compiler-option=-fno-fast-math,-mprefer-vector-width=512
//go:generate gofmt -w lmencode_amd64.go lmencode_arm64.go lmencode_wide_amd64.go

func lmStatsVector(src []float32, sums *[8]float64) (int, float32) {
	n := len(src) &^ 7
	if !vector || n == 0 {
		return 0, 0
	}
	return n, lmStatsSIMD(unsafe.Pointer(&src[0]), unsafe.Pointer(sums), n)
}

func lmEncodeVector(data []byte, src []float32, scale float32, w int) int {
	n := len(src) &^ 7
	if !vector || n == 0 {
		return 0
	}
	table := unsafe.Pointer(&lmBins8[0])
	if w == 4 {
		table = unsafe.Pointer(&lmBins4[0])
	}
	return lmEncodeNative(unsafe.Pointer(&data[0]), unsafe.Pointer(&src[0]), table, n, scale, w)
}
