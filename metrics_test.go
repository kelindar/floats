// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

package floats

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestMetrics(t *testing.T) {
	t.Run("Float8", checkMetrics[Float8])
	t.Run("Float16", checkMetrics[Float16])
}

func checkMetrics[T scalar](t *testing.T) {
	r := rand.New(rand.NewPCG(420, 9))
	for n := range 67 {
		x, y := make([]T, n+1)[1:], make([]T, n)
		z := make([]float32, n)
		var expectedSum, xy, xx, yy, dot, distance float64
		var lo, hi float32
		for i := range x {
			x[i] = roundTo[T](float32(r.NormFloat64()) * 3)
			y[i] = roundTo[T](float32(r.NormFloat64()) * 2)
			z[i] = r.Float32() - 0.5
			a, b := float64(x[i].Float32()), float64(y[i].Float32())
			expectedSum += a
			xx += a * a
			yy += b * b
			xy += a * b
			dot += a * float64(z[i])
			distance += (a - b) * (a - b)
			if i == 0 {
				lo, hi = float32(a), float32(a)
			}
			lo = min(lo, float32(a))
			hi = max(hi, float32(a))
		}
		require.InDelta(t, expectedSum, sum(x), 1e-4)
		require.InDelta(t, dot, dot32(x, z), 1e-4)
		require.InDelta(t, distance, distanceSquared(x, y), 0.001)
		require.InDelta(t, math.Sqrt(xx), norm(x), 1e-5)
		if xx*yy == 0 {
			assert.True(t, math.IsNaN(float64(cosine(x, y))))
		} else {
			require.InDelta(t, xy/math.Sqrt(xx*yy), cosine(x, y), 1e-6)
		}
		if n > 0 {
			a, b := minMax(x)
			require.Equal(t, lo, a)
			require.Equal(t, hi, b)
		}
		dst := make([]float32, n+1)
		dst[n] = 42
		normalize(dst, x)
		assert.Equal(t, float32(42), dst[n])
		scaled := make([]T, n+1)
		scaled[n] = 7
		copy(scaled, x)
		scale(scaled[:n], -1.25)
		assert.Equal(t, T(7), scaled[n])
		for i, v := range x {
			want := float64(0)
			if xx != 0 {
				want = float64(v.Float32()) / math.Sqrt(xx)
			}
			require.InDelta(t, want, dst[i], 1e-6)
			require.Equal(t, roundTo[T](v.Float32()*-1.25), scaled[i])
		}
	}
}

func TestMetricEdges(t *testing.T) {
	var x [17]Float16
	assert.Panics(t, func() { minMax(x[:0]) })
	assert.Panics(t, func() { dot32(x[:], nil) })
	assert.Panics(t, func() { distanceSquared(x[:], nil) })
	assert.Panics(t, func() { cosine(x[:], nil) })
	assert.Panics(t, func() { normalize(make([]float32, 16), x[:]) })
	x[2] = 0x8000
	lo, hi := minMax(x[:])
	assert.Equal(t, uint32(1<<31), math.Float32bits(lo))
	assert.Zero(t, math.Float32bits(hi))
	for _, i := range []int{0, 7, 8, 16} {
		for _, v := range []Float16{0x7c01, 0xffff} {
			x[i] = v
			lo, hi = minMax(x[:])
			assert.True(t, math.IsNaN(float64(lo)) && math.IsNaN(float64(hi)))
			assert.True(t, math.IsNaN(float64(cosine(x[:], x[:]))))
			x[i] = 0
		}
	}
	x[0] = 0xfc00
	x[3] = 0x7c00
	lo, hi = minMax(x[:])
	assert.True(t, math.IsInf(float64(lo), -1) && math.IsInf(float64(hi), 1))
	assert.True(t, math.IsNaN(float64(cosine(x[:], x[:]))))
}

func TestScaleBits(t *testing.T) {
	// Exercise both nibbles in every possible packed byte.
	x := NewFP4(512)
	for _, factor := range []float32{0, 1, -0.5, 1.125, 0x1p-16, 65536} {
		for i := range x.Bytes() {
			x.Bytes()[i] = byte(i)
		}
		x.Scale(factor)
		for i, got := range x.Bytes() {
			lo := New4(FromBits4(byte(i)).Float32() * factor)
			hi := New4(FromBits4(byte(i>>4)).Float32() * factor)
			require.Equal(t, lo.Bits()|hi.Bits()<<4, got)
		}
	}
	checkScale[Float8](t, 256)
	checkScale[Float16](t, 65536)
}

func checkScale[T scalar](t *testing.T, n int) {
	x := make([]T, n)
	for i := range x {
		x[i] = T(i)
	}
	for _, f := range []float32{0, 1, -0.5, 1.125, 0x1p-16, 65536} {
		dst := slices.Clone(x)
		scale(dst, f)
		for i, v := range x {
			want := roundTo[T](v.Float32() * f)
			if want != dst[i] {
				require.Equalf(t, want, dst[i], "value %d factor %g", i, f)
			}
		}
	}
}

func TestMetricAllocations(t *testing.T) {
	t.Run("Float8", checkAllocations[Float8])
	t.Run("Float16", checkAllocations[Float16])
}

func checkAllocations[T scalar](t *testing.T) {
	x, y := make([]T, 33), make([]T, 33)
	z := make([]float32, 33)
	x[0] = roundTo[T](1)
	assert.Zero(t, testing.AllocsPerRun(100, func() {
		dot32(x, z)
		cosine(x, y)
		distanceSquared(x, y)
		norm(x)
		normalize(z, x)
		sum(x)
		minMax(x)
		scale(x, 0.5)
	}))
}
