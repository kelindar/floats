//go:build (amd64 || arm64) && !noasm

package floats

import "unsafe"

//go:generate go run github.com/kelindar/gocc/cmd/gocc@v0.4.0 csrc/mx.c -s _amd64 -a amd64 -p floats -O3 -m avx2,f16c --compiler-option=-fno-fast-math
//go:generate go run github.com/kelindar/gocc/cmd/gocc@v0.4.0 csrc/mx.c -s _arm64 -a arm64 -p floats -O3 --compiler-option=-fno-fast-math
//go:generate go run github.com/kelindar/gocc/cmd/gocc@v0.4.0 csrc/dot_amd64.c -p floats -a amd64 -O3 -m avx2,f16c,fma,avx512f,avx512bw,avx512vnni --compiler-option=-fno-fast-math,-mprefer-vector-width=512
//go:generate go run github.com/kelindar/gocc/cmd/gocc@v0.4.0 csrc/dot_arm64.c -p floats -a arm64 -O3 --compiler-option=-fno-fast-math,-march=armv8-a+dotprod
//go:generate gofmt -w mx_amd64.go mx_arm64.go dot_amd64.go dot_arm64.go

func packedDotVector(x, y []byte, n int) (int, float64) {
	n &^= 31
	if !vector || n == 0 {
		return 0, 0
	}
	if dotProd {
		return n, packedDotProd(unsafe.Pointer(&x[0]), unsafe.Pointer(&y[0]), n)
	}
	return n, packedDotSIMD(unsafe.Pointer(&x[0]), unsafe.Pointer(&y[0]), n)
}

func packedDot32Vector(x []byte, y []float32) (int, float32) {
	n := len(y) &^ 7
	if !vector || n == 0 {
		return 0, 0
	}
	return n, packedDot32Native(unsafe.Pointer(&x[0]), unsafe.Pointer(&y[0]), n)
}

// MX callers validate all lengths and handle empty vectors before dispatch.
func quantizeVector(x mxBlocks, src []float32, w int) bool {
	if !vector {
		return false
	}
	mxQuantizeSIMD(unsafe.Pointer(&x.Data[0]), unsafe.Pointer(&x.Scales[0]), unsafe.Pointer(&src[0]), len(x.Scales), w)
	return true
}

func dequantizeVector(dst []float32, x mxBlocks, w int) bool {
	if !vector {
		return false
	}
	mxDequantizeSIMD(unsafe.Pointer(&dst[0]), unsafe.Pointer(&x.Data[0]), unsafe.Pointer(&x.Scales[0]), len(x.Scales), w)
	return true
}

func mxDotDispatch(x mxBlocks, y mxBlocks, w int) float64 {
	if !vector {
		return x.dotPortable(y, w)
	}
	if dotProd && w == 4 {
		return mxDotProd(unsafe.Pointer(&x.Data[0]), unsafe.Pointer(&x.Scales[0]), unsafe.Pointer(&y.Data[0]), unsafe.Pointer(&y.Scales[0]), len(x.Scales))
	}
	return mxDotSIMD(unsafe.Pointer(&x.Data[0]), unsafe.Pointer(&x.Scales[0]), unsafe.Pointer(&y.Data[0]), unsafe.Pointer(&y.Scales[0]), len(x.Scales), w)
}

func mxDot32Dispatch(x mxBlocks, y []float32, w int) float32 {
	if !vector {
		return x.dot32Portable(y, w)
	}
	return mxDot32Native(unsafe.Pointer(&x.Data[0]), unsafe.Pointer(&x.Scales[0]), unsafe.Pointer(&y[0]), len(x.Scales), w)
}

func packedEncodeVector(dst []byte, src []float32) int {
	n := len(src) &^ 7
	if !vector || n == 0 {
		return 0
	}
	packedEncodeSIMD(unsafe.Pointer(&dst[0]), unsafe.Pointer(&src[0]), n)
	return n
}

func packedDecodeVector(dst []float32, src []byte) int {
	n := len(dst) &^ 7
	if !vector || n == 0 {
		return 0
	}
	packedDecodeSIMD(unsafe.Pointer(&dst[0]), unsafe.Pointer(&src[0]), n)
	return n
}

func (x compact) scalePointer() unsafe.Pointer {
	if x.scales == nil {
		return nil
	}
	return unsafe.Pointer(&x.scales[0])
}

func (x compact) sumVector() (int, float64) {
	groups := x.n / 8
	if !vector || groups == 0 {
		return 0, 0
	}
	return groups * 8, compactSumSIMD(unsafe.Pointer(&x.data[0]), x.scalePointer(), groups, x.width)
}

func (x compact) distanceVector(y compact) (int, float64) {
	groups := x.n / 8
	if !vector || groups == 0 {
		return 0, 0
	}
	return groups * 8, compactDistanceSIMD(unsafe.Pointer(&x.data[0]), x.scalePointer(), unsafe.Pointer(&y.data[0]), y.scalePointer(), groups, x.width)
}

func (x compact) minMaxVector() (int, float32, float32) {
	groups := x.n / 8
	if !vector || groups == 0 {
		v := x.at(0)
		return 1, v, v
	}
	var out [2]float32
	compactMinMaxSIMD(unsafe.Pointer(&out), unsafe.Pointer(&x.data[0]), x.scalePointer(), groups, x.width)
	return groups * 8, out[0], out[1]
}

func (x compact) scaleVector(factor float32) int {
	blocks := x.n / MXBlockSize
	if !vector || blocks == 0 {
		return 0
	}
	data := unsafe.Pointer(&x.data[0])
	if x.scales == nil {
		var table [16]byte
		for i, v := range table4 {
			table[i] = New4(v * factor).Bits()
		}
		packedScaleSIMD(data, unsafe.Pointer(&table[0]), blocks)
	} else {
		mxScaleSIMD(data, x.scalePointer(), blocks, factor, x.width)
	}
	return blocks * MXBlockSize
}

func normalizeWideVector(dst []float32, inv float64) int {
	n := len(dst) &^ 7
	if !vector || n == 0 {
		return 0
	}
	normalizeWideSIMD(unsafe.Pointer(&dst[0]), n, inv)
	return n
}

func mxCosineDispatch(x, y mxBlocks, w int) float32 {
	if !vector || len(x.Scales) == 0 {
		return mxCosinePortable(x, y, w)
	}
	var sums [3]float64
	a, sa := unsafe.Pointer(&x.Data[0]), unsafe.Pointer(&x.Scales[0])
	b, sb := unsafe.Pointer(&y.Data[0]), unsafe.Pointer(&y.Scales[0])
	if w == 4 {
		mxCosine4SIMD(unsafe.Pointer(&sums), a, sa, b, sb, len(x.Scales))
	} else {
		mxCosine8SIMD(unsafe.Pointer(&sums), a, sa, b, sb, len(x.Scales))
	}
	return similarity(sums[0], sums[1], sums[2])
}
