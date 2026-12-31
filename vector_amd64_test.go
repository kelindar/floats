// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

//go:build !noasm

package floats

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
)

// This test must stay serial. Only disable hardware support, never force it on.
func TestPortableDispatch(t *testing.T) {
	previous := vector
	vector = false
	t.Cleanup(func() { vector = previous })
	t.Run("flat", TestFlatDots)
	t.Run("single", TestFP32)
	t.Run("ggml", TestGGML)
	t.Run("arithmetic", TestQArithmetic)
	t.Run("mixed-blocks", TestQCross)
	t.Run("pairs", TestMixedPairs)
	t.Run("batch", TestAxpy)
	t.Run("cosine", TestPackedCosine)
	t.Run("cosine-batch", TestCosineBatch)
	t.Run("layout", TestBatchLayout)
	t.Run("search", TestSearch)
	t.Run("extremes", TestSearchExtremes)
	t.Run("units", TestSearchUnits)
	checkMetrics[Float16](t)
	var src, dst [32]float32
	src[0], src[31] = 1, 2
	x := NewQ4(32)
	x.Encode(src[:])
	assert.True(t, x.Equal(x))
	assert.False(t, x.Equal(NewQ4(32)))
	x.Decode(dst[:])
	assert.Equal(t, src, dst)
	assert.Equal(t, float32(5), x.Dot(x))
	assert.Equal(t, float32(1), x.Cosine(x))
	assert.Equal(t, float32(5), x.Dot(src[:]))
	assert.Zero(t, x.Quadrance(src[:]))
	y := NewQ8(32)
	y.Encode(src[:])
	y.Decode(dst[:])
	assert.Zero(t, y.Quadrance(dst[:]))
	x.Normalize(dst[:])
	x.Decode(dst[:])
	x.Scale(2)
	assert.Equal(t, float32(6), x.Sum())
	assert.Equal(t, float32(0), x.Quadrance(x))
	lo, hi := x.MinMax()
	assert.Zero(t, lo)
	assert.Equal(t, float32(4), hi)
	p := NewFP4(32)
	p.Encode(dst[:])
	p.Decode(src[:])
	assert.Equal(t, dst, src)
	assert.Equal(t, float32(5), p.Dot(p))
	assert.Equal(t, float32(5), p.Dot(src[:]))
}

// Exercise the AVX2 fallback even on machines with AVX-512 VNNI.
func TestBaselineDots(t *testing.T) {
	previous := dotProd
	dotProd = false
	t.Cleanup(func() { dotProd = previous })
	t.Run("ggml", TestGGML)
	t.Run("arithmetic", TestQArithmetic)
	t.Run("mixed-blocks", TestQCross)
	t.Run("pairs", TestMixedPairs)
	t.Run("batch", TestAxpy)
	t.Run("cosine", TestPackedCosine)
	t.Run("cosine-batch", TestCosineBatch)
	t.Run("parity", TestQParity)
	t.Run("half", TestQHalfConversion)
	t.Run("search", TestSearch)
	t.Run("extremes", TestSearchExtremes)
	t.Run("units", TestSearchUnits)
	t.Run("packed", TestPackedDots)
	t.Run("flat", TestFlatDots)
	t.Run("single", TestFP32)
	t.Run("flat-special", TestFlatSpecial)
	t.Run("chunks", TestPackedDotChunks)
	t.Run("overflow", TestPackedDot32Overflow)
}

// Include every tail and use unaligned sub-slices to exercise both SIMD widths.
func TestFlatDots(t *testing.T) {
	for n := range 130 {
		a, b := NewFP8(n + 1)[1:], NewFP8(n + 1)[1:]
		x, y := NewFP16(n + 1)[1:], NewFP16(n + 1)[1:]
		q := make([]float32, n+1)[1:]
		var want, distance float32
		for i := range n {
			v := float32(i%11-5) * .5
			q[i] = float32(i%17 - 8)
			a.Set(i, v)
			b.Set(i, q[i])
			x.Set(i, v)
			y.Set(i, q[i])
			want += v * q[i]
			distance += (v - q[i]) * (v - q[i])
		}
		assert.Equal(t, distance, a.Quadrance(y))
		assert.Equal(t, distance, x.Quadrance(q))
		assert.Equal(t, want, a.Dot(b))
		assert.Equal(t, want, x.Dot(y))
		assert.Equal(t, want, a.Dot(q))
		assert.Equal(t, want, x.Dot(q))
	}
}

func TestFlatSpecial(t *testing.T) {
	const n = 56
	a, b := NewFP8(n), NewFP8(n)
	x, y := NewFP16(n), NewFP16(n)
	q := make([]float32, n)
	for i := range n {
		b[i] = New8(1)
		y[i] = New16(1)
		a[i] = Float8(0x7f | ((i & 1) << 7))
		x[i] = Float16(0x7c01)
		assert.True(t, math.IsNaN(float64(a.Dot(b))))
		assert.True(t, math.IsNaN(float64(b.Dot(a))))
		assert.True(t, math.IsNaN(float64(a.Dot(q))))
		assert.True(t, math.IsNaN(float64(x.Dot(y))))
		assert.True(t, math.IsNaN(float64(x.Dot(q))))
		x[i] = Float16(0xfc00)
		assert.True(t, math.IsInf(float64(x.Dot(y)), -1))
		assert.True(t, math.IsNaN(float64(x.Dot(q))))
		a[i], x[i] = 0, 0
	}
	q[n-1] = math.SmallestNonzeroFloat32
	assert.Equal(t, q[n-1], b.Dot(q))
	assert.Equal(t, q[n-1], y.Dot(q))
	q[0] = math.MaxFloat32
	q[16] = -math.MaxFloat32
	assert.Equal(t, q[n-1], b.Dot(q))
	assert.Equal(t, q[n-1], y.Dot(q))
}
