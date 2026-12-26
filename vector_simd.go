//go:build (amd64 || arm64) && !noasm

package floats

import "unsafe"

//go:generate go run github.com/kelindar/gocc/cmd/gocc@v0.4.0 csrc/simd_amd64.c -p floats -a amd64 -O3 -m avx2,f16c --compiler-option=-fno-fast-math,-fno-unroll-loops
//go:generate go run github.com/kelindar/gocc/cmd/gocc@v0.4.0 csrc/simd_arm64.c -p floats -a arm64 -O3 --compiler-option=-fno-fast-math,-fno-unroll-loops
//go:generate gofmt -w simd_amd64.go simd_arm64.go

func encodeVector[T scalar](dst []T, src []float32) int {
	n := len(src) &^ 7
	if !vector || n == 0 {
		return 0
	}
	d, s := unsafe.Pointer(&dst[0]), unsafe.Pointer(&src[0])
	switch any(dst).(type) {
	case []Float4:
		encode4(d, s, n)
	case []Float8:
		encode8(d, s, n)
	case []Float16:
		encode16(d, s, n)
	}
	return n
}

func decodeVector[T scalar](dst []float32, src []T) int {
	n := len(src) &^ 7
	if !vector || n == 0 {
		return 0
	}
	d, s := unsafe.Pointer(&dst[0]), unsafe.Pointer(&src[0])
	switch any(src).(type) {
	case []Float4:
		decode4(d, s, n)
	case []Float8:
		decode8(d, s, n)
	case []Float16:
		decode16(d, s, n)
	}
	return n
}

func dotVector[T scalar](a, b []T) (int, float32) {
	n := len(a) &^ 7
	if !vector || n == 0 {
		return 0, 0
	}
	x, y := unsafe.Pointer(&a[0]), unsafe.Pointer(&b[0])
	if s, ok := flatWide(x, y, n, width[T](), 0); ok {
		return n, s
	}
	switch any(a).(type) {
	case []Float4:
		return n, dot4(x, y, n)
	case []Float8:
		return n, dot8(x, y, n)
	default:
		return n, dot16(x, y, n)
	}
}

func width[T scalar]() int {
	var zero T
	switch any(zero).(type) {
	case Float4:
		return 4
	case Float8:
		return 8
	default:
		return 16
	}
}

func sumVector[T scalar](x []T) (int, float32) {
	n := len(x) &^ 7
	if !vector || n == 0 {
		return 0, 0
	}
	return n, sumSIMD(unsafe.Pointer(&x[0]), n, width[T]())
}

func dot32Vector[T scalar](x []T, y []float32) (int, float32) {
	n := len(x) &^ 7
	if !vector || n == 0 {
		return 0, 0
	}
	a, b := unsafe.Pointer(&x[0]), unsafe.Pointer(&y[0])
	w := width[T]()
	if s, ok := flatWide(a, b, n, w, 1); ok {
		return n, s
	}
	return n, dot32SIMD(a, b, n, w)
}

func distanceVector[T scalar](x, y []T) (int, float32) {
	n := len(x) &^ 7
	if !vector || n == 0 {
		return 0, 0
	}
	return n, distanceSIMD(unsafe.Pointer(&x[0]), unsafe.Pointer(&y[0]), n, width[T]())
}

func cosineVector[T scalar](x, y []T) (int, [3]float32) {
	var out [3]float32
	n := len(x) &^ 7
	if !vector || n == 0 {
		return 0, out
	}
	cosineSIMD(unsafe.Pointer(&out), unsafe.Pointer(&x[0]), unsafe.Pointer(&y[0]), n, width[T]())
	return n, out
}

func minmaxVector[T scalar](x []T) (int, float32, float32) {
	n := len(x) &^ 7
	if !vector || n == 0 {
		v := x[0].Float32()
		return 1, v, v
	}
	var out [2]float32
	minmaxSIMD(unsafe.Pointer(&out), unsafe.Pointer(&x[0]), n, width[T]())
	return n, out[0], out[1]
}

func scaleVector[T scalar](dst, x []T, factor float32) int {
	n := len(x) &^ 7
	if !vector || n == 0 {
		return 0
	}
	scaleSIMD(unsafe.Pointer(&dst[0]), unsafe.Pointer(&x[0]), n, factor, width[T]())
	return n
}

func normalizeVector[T scalar](dst []float32, x []T, factor float32) int {
	n := len(x) &^ 7
	if !vector || n == 0 {
		return 0
	}
	normalizeSIMD(unsafe.Pointer(&dst[0]), unsafe.Pointer(&x[0]), n, factor, width[T]())
	return n
}
func squaresVector[T scalar](x []T) (int, float32) {
	n := len(x) &^ 7
	if !vector || n == 0 {
		return 0, 0
	}
	return n, squaresSIMD(unsafe.Pointer(&x[0]), n, width[T]())
}
