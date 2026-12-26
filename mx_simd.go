//go:build (amd64 || arm64) && !noasm

package floats

import (
	"math"
	"unsafe"
)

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

func axpyVector(dst []float32, data []byte, scales []E8M0, w int, alpha float32) int {
	n := len(dst) &^ 7
	if !vector || n == 0 {
		return 0
	}
	axpySIMD(unsafe.Pointer(&dst[0]), unsafe.Pointer(&data[0]), unsafe.Pointer(unsafe.SliceData(scales)), n, w, alpha)
	return n
}

// Score four rows per call, sharing query loads. Dot32 handles leftovers.
func batchVector[V Vector](dst []float32, rows []V, query []float32) int {
	n := len(query)
	if !vector || n == 0 || n%32 != 0 {
		return 0
	}
	q := unsafe.Pointer(&query[0])
	i := 0
	for ; i+4 <= len(rows); i += 4 {
		var data, scales [4]unsafe.Pointer
		out := unsafe.Pointer(&dst[i])
		ptr := unsafe.Pointer(&data)
		switch r := any(rows[i : i+4]).(type) {
		case []FP4:
			for j := range data {
				data[j] = unsafe.Pointer(&r[j].data[0])
			}
			packedBatchNative(out, ptr, q, n)
			for j := range data {
				if math.Float32bits(dst[i+j])&0x7fffffff >= 0x7f800000 {
					dst[i+j] = r[j].dot32Retry(query)
				}
			}
		case []FP8:
			for j := range data {
				data[j] = unsafe.Pointer(&r[j][0])
			}
			flatBatchNative(out, ptr, q, n, 8)
		case []FP16:
			for j := range data {
				data[j] = unsafe.Pointer(&r[j][0])
			}
			flatBatchNative(out, ptr, q, n, 16)
		case []MXFP4:
			for j := range data {
				data[j], scales[j] = unsafe.Pointer(&r[j].Data[0]), unsafe.Pointer(&r[j].Scales[0])
			}
			mxBatchNative(out, ptr, unsafe.Pointer(&scales), q, n/32, 4)
		case []MXFP8:
			for j := range data {
				data[j], scales[j] = unsafe.Pointer(&r[j].Data[0]), unsafe.Pointer(&r[j].Scales[0])
			}
			mxBatchNative(out, ptr, unsafe.Pointer(&scales), q, n/32, 8)
		}
	}
	return i
}

func packedCosineVector(x, y FP4) (int, [3]float64) {
	var sums [3]float64
	if !vector {
		return 0, sums
	}

	// Even at maximum magnitude the integer reductions fit in int32.
	n := x.n &^ 31
	for i := 0; i < n; {
		count := min(1<<23, n-i)
		var part [3]float64
		packedCosineNative(unsafe.Pointer(&part), unsafe.Pointer(&x.data[i/2]), unsafe.Pointer(&y.data[i/2]), count)
		for j := range sums {
			sums[j] += part[j]
		}
		i += count
	}
	return n, sums
}

func vectorStorage[V Vector](v V) (data []byte, scales []E8M0, width int) {
	switch x := any(v).(type) {
	case FP4:
		return x.data, nil, 4
	case FP8:
		return x.Bytes(), nil, 8
	case FP16:
		return x.Bytes(), nil, 16
	case MXFP4:
		return x.Data, x.Scales, 4
	default:
		y := any(v).(MXFP8)
		return y.Data, y.Scales, 8
	}
}

func convertVector[D, S Vector](dst D, src S, n int) int {
	blocks := n / MXBlockSize
	if !vector || blocks == 0 {
		return 0
	}
	d, ds, dw := vectorStorage(dst)
	s, ss, sw := vectorStorage(src)
	// Pack the two widths to fit gocc's six-argument amd64 ABI.
	convertSIMD(unsafe.Pointer(&d[0]), unsafe.Pointer(unsafe.SliceData(ds)), unsafe.Pointer(&s[0]), unsafe.Pointer(unsafe.SliceData(ss)), blocks, dw<<8|sw)
	return blocks * MXBlockSize
}
