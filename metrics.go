// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

package floats

import "math"

// dot32 returns the inner product with a float32 vector. Unequal lengths panic.
func dot32[T scalar](x []T, y []float32) float32 {
	if len(x) != len(y) {
		panic("floats: unequal lengths")
	}
	n, s := dot32Vector(x, y)
	for i := n; i < len(x); i++ {
		s += widen(x[i]) * y[i]
	}
	return s
}

// sum adds the elements of x using float32 accumulation.
func sum[T scalar](x []T) float32 {
	n, s := sumVector(x)
	for _, v := range x[n:] {
		s += widen(v)
	}
	return s
}

// distanceSquared returns the squared Euclidean distance. Unequal lengths panic.
func distanceSquared[T scalar](x, y []T) float32 {
	if len(x) != len(y) {
		panic("floats: unequal lengths")
	}
	n, s := distanceVector(x, y)
	for i := n; i < len(x); i++ {
		d := widen(x[i]) - widen(y[i])
		s += d * d
	}
	return s
}

// norm returns the Euclidean length of x.
func norm[T scalar](x []T) float32 {
	n, s := squaresVector(x)
	for _, v := range x[n:] {
		a := widen(v)
		s += a * a
	}
	return float32(math.Sqrt(float64(s)))
}

// cosine returns cosine similarity in one pass. A zero norm or nonfinite
// element yields NaN. Unequal lengths panic.
func cosine[T scalar](x, y []T) float32 {
	if len(x) != len(y) {
		panic("floats: unequal lengths")
	}
	n, s := cosineVector(x, y)
	xy, xx, yy := s[0], s[1], s[2]
	for i := n; i < len(x); i++ {
		a, b := widen(x[i]), widen(y[i])
		xy += a * b
		xx += a * a
		yy += b * b
	}
	// Widen before multiplying the squared norms and bound roundoff at ±1.
	v := float32(float64(xy) / math.Sqrt(float64(xx)*float64(yy)))
	return min(float32(1), max(float32(-1), v))
}

// minMax returns the smallest and largest elements, respecting signed zeros.
// It panics for empty input. If any element is NaN, both results are NaN.
func minMax[T scalar](x []T) (float32, float32) {
	if len(x) == 0 {
		panic("floats: empty input")
	}
	n, lo, hi := minmaxVector(x)
	for _, v := range x[n:] {
		f := widen(v)
		lo = min(lo, f)
		hi = max(hi, f)
	}
	if lo != lo || hi != hi {
		nan := float32(math.NaN())
		return nan, nan
	}
	return lo, hi
}

// scale multiplies x in place, rounding to its storage format.
func scale[T scalar](x []T, factor float32) {
	for i := scaleVector(x, factor); i < len(x); i++ {
		x[i] = roundTo[T](widen(x[i]) * factor)
	}
}

// normalize writes x divided by its Euclidean length into caller-owned dst.
// The float32 output preserves small components. Zero vectors produce zeros.
// A short destination panics before any write.
func normalize[T scalar](dst []float32, x []T) {
	if len(dst) < len(x) {
		panic("floats: short destination")
	}
	norm := norm(x)
	if norm == 0 {
		clear(dst[:len(x)])
		return
	}
	factor := 1 / norm
	n := normalizeVector(dst, x, factor)
	for i := n; i < len(x); i++ {
		dst[i] = widen(x[i]) * factor
	}
}
