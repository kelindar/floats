// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

//go:build (amd64 || arm64) && !noasm

package floats

import (
	"unsafe"

	"github.com/kelindar/floats/internal/fpsimd"
)

func encodeVector[T scalar](dst []T, src []float32) int {
	n := len(src) &^ 7
	if !vector || n == 0 {
		return 0
	}
	d, s := unsafe.Pointer(&dst[0]), unsafe.Pointer(&src[0])
	if width[T]() == 8 {
		encodeByte(d, s, n)
	} else {
		return encodeHalf(d, s, len(src))
	}
	return n
}

func decodeVector[T scalar](dst []float32, src []T) int {
	n := len(src) &^ 7
	if !vector || n == 0 {
		return 0
	}
	d, s := unsafe.Pointer(&dst[0]), unsafe.Pointer(&src[0])
	if width[T]() == 8 {
		fpsimd.Decode8(d, s, n)
	} else {
		return decodeHalf(d, s, len(src))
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
	if width[T]() == 8 {
		return n, fpsimd.Dot8(x, y, n)
	}
	return n, fpsimd.Dot16(x, y, n)
}

func sumVector[T scalar](x []T) (int, float32) {
	n := len(x) &^ 7
	if !vector || n == 0 {
		return 0, 0
	}
	return n, fpsimd.Sum(unsafe.Pointer(&x[0]), n, width[T]())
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
	return n, fpsimd.Dot32(a, b, n, w)
}

func distanceVector[T scalar](x, y []T) (int, float32) {
	n := len(x) &^ 7
	if !vector || n == 0 {
		return 0, 0
	}
	return n, fpsimd.Distance(unsafe.Pointer(&x[0]), unsafe.Pointer(&y[0]), n, width[T]())
}

func cosineVector[T scalar](x, y []T) (int, [3]float32) {
	var out [3]float32
	n := len(x) &^ 7
	if !vector || n == 0 {
		return 0, out
	}
	fpsimd.Cosine(unsafe.Pointer(&out), unsafe.Pointer(&x[0]), unsafe.Pointer(&y[0]), n, width[T]())
	return n, out
}

func minmaxVector[T scalar](x []T) (int, float32, float32) {
	n := len(x) &^ 7
	if !vector || n == 0 {
		v := widen(x[0])
		return 1, v, v
	}
	var out [2]float32
	fpsimd.MinMax(unsafe.Pointer(&out), unsafe.Pointer(&x[0]), n, width[T]())
	return n, out[0], out[1]
}

func scaleVector[T scalar](x []T, factor float32) int {
	n := len(x) &^ 7
	if !vector || n == 0 {
		return 0
	}
	fpsimd.Scale(unsafe.Pointer(&x[0]), n, factor, width[T]())
	return n
}

func normalizeVector[T scalar](dst []float32, x []T, factor float32) int {
	n := len(x) &^ 7
	if !vector || n == 0 {
		return 0
	}
	fpsimd.Normalize(unsafe.Pointer(&dst[0]), unsafe.Pointer(&x[0]), n, factor, width[T]())
	return n
}
func squaresVector[T scalar](x []T) (int, float32) {
	n := len(x) &^ 7
	if !vector || n == 0 {
		return 0, 0
	}
	return n, fpsimd.Squares(unsafe.Pointer(&x[0]), n, width[T]())
}

func singleVector(x, y []float32, op int) (int, [3]float64) {
	var s [3]float64
	n := len(x) &^ 7
	if !vector || n == 0 {
		return 0, s
	}
	reduce32Native(unsafe.Pointer(&s), unsafe.Pointer(&x[0]), unsafe.Pointer(&y[0]), n, op)
	return n, s
}
func singleExtrema(x []float32) (int, float32, float32) {
	n := len(x) &^ 7
	if !vector || n == 0 {
		return 1, x[0], x[0]
	}
	var out [2]float32
	fpsimd.Extrema32(unsafe.Pointer(&out), unsafe.Pointer(&x[0]), n)
	return n, out[0], out[1]
}
func singleScale(dst, x []float32, factor float64) int {
	n := len(x) &^ 7
	if !vector || n == 0 {
		return 0
	}
	fpsimd.Scale32(unsafe.Pointer(&dst[0]), unsafe.Pointer(&x[0]), n, factor)
	return n
}
func singleAxpy(dst, x []float32, alpha float32) int {
	n := len(x) &^ 7
	if !vector || n == 0 {
		return 0
	}
	fpsimd.Axpy32(unsafe.Pointer(&dst[0]), unsafe.Pointer(&x[0]), n, alpha)
	return n
}
