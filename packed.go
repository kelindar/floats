// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

package floats

import "math"

func (x FP4) read(i int, dst []float32) int {
	n := min(32, x.n-i)
	NewFP4(n, x.data[i/2:]).Decode(dst)
	return n
}

// Scale multiplies all values in place and rounds to E2M1.
func (x FP4) Scale(factor float32) {
	var buf [32]float32
	for i := x.scaleVector(factor); i < x.n; i += 32 {
		n := x.read(i, buf[:])
		for j := range buf[:n] {
			buf[j] *= factor
		}
		NewFP4(n, x.data[i/2:]).Encode(buf[:n])
	}
}

func (x FP4) at(i int) float32 {
	return nibble(x.data, i)
}

// Sum returns the sum of the elements.
func (x FP4) Sum() float32 {
	n, s := x.sumVector()
	for i := n; i < x.n; i++ {
		s += float64(x.at(i))
	}
	return float32(s)
}

// MinMax returns both extrema. Empty input panics.
func (x FP4) MinMax() (float32, float32) {
	if x.n == 0 {
		panic("floats: empty input")
	}
	n, lo, hi := x.minMaxVector()
	for i := n; i < x.n; i++ {
		v := x.at(i)
		lo = min(lo, v)
		hi = max(hi, v)
	}
	return lo, hi
}

// Quadrance returns the squared Euclidean (L2) distance to a vector or []float32.
func (x FP4) Quadrance[Y operand](y Y) float32 { return Quadrance(x, y) }

func (x FP4) distance(y FP4) float32 {
	if x.n != y.n {
		panic("floats: unequal lengths")
	}
	n, s := x.distanceVector(y)
	for i := n; i < x.n; i++ {
		d := float64(x.at(i)) - float64(y.at(i))
		s += d * d
	}
	return float32(s)
}

func (x FP4) norm() float64 {
	if x.n == 0 {
		return 0
	}
	return math.Sqrt(float64(x.dot(x)))
}

// Normalize writes a unit vector into dst, or zeros for a zero vector.
func (x FP4) Normalize(dst []float32) {
	if len(dst) < x.n {
		panic("floats: short destination")
	}
	length := x.norm()
	if length == 0 {
		clear(dst[:x.n])
		return
	}
	inv := 1 / length
	for i := x.normalizeVector(dst, inv); i < x.n; i++ {
		dst[i] = float32(float64(x.at(i)) * inv)
	}
}

// Norm returns the Euclidean length.
func (x FP4) Norm() float32 { return float32(x.norm()) }

func (x FP4) cosine(y FP4) float32 {
	if x.n != y.n {
		panic("floats: unequal lengths")
	}
	n, sums := packedCosineVector(x, y)
	for i := n; i < x.n; i++ {
		a, b := float64(nibble(x.data, i)), float64(nibble(y.data, i))
		sums[0] += a * b
		sums[1] += a * a
		sums[2] += b * b
	}
	return similarity(sums[0], sums[1], sums[2])
}
