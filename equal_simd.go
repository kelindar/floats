//go:build (amd64 || arm64) && !noasm

package floats

import "unsafe"

//go:generate go run github.com/kelindar/gocc/cmd/gocc@v0.4.0 csrc/equal.c -s _amd64 -a amd64 -p floats -O3 -m avx2,f16c --compiler-option=-fno-fast-math
//go:generate go run github.com/kelindar/gocc/cmd/gocc@v0.4.0 csrc/equal.c -s _arm64 -a arm64 -p floats -O3 --compiler-option=-fno-fast-math
//go:generate gofmt -w equal_amd64.go equal_arm64.go

// n is rounded down to a whole number of 16-byte groups by each caller.
func equalVector(x, y []byte, n, w int) (int, bool) {
	if !vector || n == 0 {
		return 0, true
	}
	return n, equalSIMD(unsafe.Pointer(&x[0]), unsafe.Pointer(&y[0]), n/8*w, w) != 0
}

func mxEqualDispatch(x, y mxBlocks, w int) bool {
	if !vector || len(x.Scales) == 0 {
		return x.equalPortable(y, w)
	}
	return mxEqualSIMD(unsafe.Pointer(&x.Data[0]), unsafe.Pointer(&x.Scales[0]), unsafe.Pointer(&y.Data[0]), unsafe.Pointer(&y.Scales[0]), len(x.Scales), w) != 0
}
