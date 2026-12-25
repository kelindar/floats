package floats

import "math"

// dot32 returns the inner product with a float32 vector. Unequal lengths panic.
func dot32[T scalar](x []T, y []float32) float32 {
	if len(x) != len(y) {
		panic("floats: unequal lengths")
	}
	n, s := dot32Vector(x, y)
	for i := n; i < len(x); i++ {
		s += x[i].Float32() * y[i]
	}
	return s
}

// sum adds the elements of x using float32 accumulation.
func sum[T scalar](x []T) float32 {
	n, s := sumVector(x)
	for _, v := range x[n:] {
		s += v.Float32()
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
		d := x[i].Float32() - y[i].Float32()
		s += d * d
	}
	return s
}

// norm returns the Euclidean length of x.
func norm[T scalar](x []T) float32 {
	n, s := squaresVector(x)
	for _, v := range x[n:] {
		a := v.Float32()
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
		a, b := x[i].Float32(), y[i].Float32()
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
		f := v.Float32()
		lo = min(lo, f)
		hi = max(hi, f)
	}
	if lo != lo || hi != hi {
		nan := float32(math.NaN())
		return nan, nan
	}
	return lo, hi
}

// scale writes x multiplied by factor into caller-owned dst, rounding to T.
// Identical slices are allowed. Other overlap is unsupported. A short
// destination panics before any write.
func scale[T scalar](dst, x []T, factor float32) {
	if len(dst) < len(x) {
		panic("floats: short destination")
	}
	n := scaleVector(dst, x, factor)
	for i := n; i < len(x); i++ {
		dst[i] = roundTo[T](x[i].Float32() * factor)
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
		dst[i] = x[i].Float32() * factor
	}
}
