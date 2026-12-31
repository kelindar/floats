// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

package floats

import (
	"math"
	"math/rand/v2"
	"runtime"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestSearch(t *testing.T) {
	for _, n := range []int{0, 1, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 96, 384, 768, 1536, 3072, 3073} {
		checkSearch(t, NewFP4(n))
		checkSearch(t, NewFP8(n))
		checkSearch(t, NewFP16(n))
		checkSearch(t, NewFP32(n))
		if n%32 == 0 {
			checkSearch(t, NewQ4(n))
			checkSearch(t, NewQ8(n))
		}
	}
}

func checkSearch[V Vector](t *testing.T, x V) {
	t.Helper()
	n := x.Len()
	q := make([]float32, n+1)[1:]
	src := make([]float32, n)
	assert.Panics(t, func() { DotNorm(x, make([]float32, n+1)) })
	assert.Panics(t, func() { Cosine(x, make([]float32, n+1)) })
	d, s := DotNorm(x, q)
	assert.Zero(t, d)
	assert.Zero(t, s)
	assert.True(t, math.IsNaN(float64(Cosine(x, q))))
	assert.Zero(t, testing.AllocsPerRun(5, func() { DotNorm(x, q); Cosine(x, q) }))
	if n == 0 {
		return
	}
	r := rand.New(rand.NewPCG(31, uint64(n)))
	var maxDot, maxNorm, maxCos float64
	for trial := range 12 {
		for i := range src {
			src[i] = float32(r.NormFloat64())
			q[i] = float32(r.NormFloat64())
		}
		x.Encode(src)
		if trial == 0 {
			x.Decode(q)
		}
		var xy, xx, yy float64
		for i := range q {
			a, b := float64(x.At(i)), float64(q[i])
			xy += a * b
			xx += a * a
			yy += b * b
		}
		dot, norm := DotNorm(x, q)
		cos := Cosine(x, q)
		if xx*yy == 0 {
			require.True(t, math.IsNaN(float64(cos)))
			continue
		}
		length := math.Sqrt(xx * yy)
		maxDot = max(maxDot, math.Abs(float64(dot)-xy)/length)
		maxNorm = max(maxNorm, math.Abs(float64(norm)-xx)/xx)
		maxCos = max(maxCos, math.Abs(float64(cos)-xy/length))
	}
	require.Less(t, max(maxDot, maxNorm, maxCos), 2e-6, "%T len=%d", x, n)
	if n >= 384 && n%32 == 0 {
		t.Logf("%T n=%d max normalized dot %.3g relative norm2 %.3g absolute cosine %.3g", x, n, maxDot, maxNorm, maxCos)
	}
}

func TestSearchExtremes(t *testing.T) {
	for _, n := range []int{32, 64, 96} {
		checkQueries(t, NewFP4(n))
		checkQueries(t, NewFP8(n))
		checkQueries(t, NewFP16(n))
		checkQueries(t, NewFP32(n))
		checkQueries(t, NewQ4(n))
		checkQueries(t, NewQ8(n))
	}
	var q [64]float32
	q[31] = 1
	x, y := NewFP8(64), NewFP16(64)
	x[63], y[63] = 0xff, 0x7c01
	checkNaNSearch(t, x, q[:])
	checkNaNSearch(t, y, q[:])
	y[63] = 0x7c00
	q[63] = 1
	d, s := DotNorm(y, q[:])
	assert.True(t, math.IsInf(float64(d), 1) && math.IsInf(float64(s), 1))
	assert.True(t, math.IsNaN(float64(Cosine(y, q[:]))))
}

func checkQueries[V Vector](t *testing.T, x V) {
	q := make([]float32, x.Len())
	i := len(q) - 1
	q[i] = 1
	x.Encode(q)
	for _, v := range []float32{0, math.SmallestNonzeroFloat32, -math.MaxFloat32, 0x1p-60, 0x1p30, float32(math.Inf(1)), float32(math.NaN())} {
		q[i] = v
		d, s := DotNorm(x, q)
		c := Cosine(x, q)
		require.Equal(t, x.At(i)*x.At(i), s)
		if math.IsNaN(float64(v)) {
			require.True(t, math.IsNaN(float64(d)))
		} else {
			require.Equal(t, x.At(i)*v, d)
		}
		if v == 0 || math.IsInf(float64(v), 0) || math.IsNaN(float64(v)) {
			require.True(t, math.IsNaN(float64(c)))
		} else {
			require.Equal(t, float32(math.Copysign(1, float64(v))), c)
		}
	}
}

func checkNaNSearch[V Vector](t *testing.T, x V, q []float32) {
	d, s := DotNorm(x, q)
	assert.True(t, math.IsNaN(float64(d)))
	assert.True(t, math.IsNaN(float64(s)))
	assert.True(t, math.IsNaN(float64(Cosine(x, q))))
}

func TestSearchUnaligned(t *testing.T) {
	checkSearch(t, NewFP4(65, make([]byte, 34)[1:]))
	checkSearch(t, NewFP8(65, make([]byte, 66)[1:]))
	if runtime.GOARCH == "amd64" || runtime.GOARCH == "arm64" {
		checkSearch(t, NewFP16(65, make([]byte, 131)[1:]))
	}
	checkSearch(t, NewQ4(64, make([]byte, 37)[1:]))
	checkSearch(t, NewQ8(64, make([]byte, 69)[1:]))
}

func FuzzSearch(f *testing.F) {
	for _, n := range []int{1, 31, 32, 33, 64, 65, 384} {
		buf := make([]byte, n)
		for i := range buf {
			buf[i] = byte(31 * i)
		}
		f.Add(buf)
	}
	f.Fuzz(func(t *testing.T, buf []byte) {
		n := min(len(buf), 3072)
		src, q := make([]float32, n), make([]float32, n)
		for i := range src {
			src[i] = float32(int8(buf[i])) / 16
			q[i] = float32(int8(buf[n-i-1])) / 32
		}
		fuzzSearch(t, NewFP4(n), src, q)
		fuzzSearch(t, NewFP8(n), src, q)
		fuzzSearch(t, NewFP16(n), src, q)
		fuzzSearch(t, NewFP32(n), src, q)
		n -= n % QBlockSize
		fuzzSearch(t, NewQ4(n), src[:n], q[:n])
		fuzzSearch(t, NewQ8(n), src[:n], q[:n])
	})
}

func fuzzSearch[V Vector](t *testing.T, x V, src, q []float32) {
	x.Encode(src)
	var xy, xx, yy, distance float64
	for i, v := range q {
		a, b := float64(x.At(i)), float64(v)
		distance += (a - b) * (a - b)
		xy += a * b
		xx += a * a
		yy += b * b
	}
	require.InDelta(t, distance, Quadrance(x, q), distance*2e-7)
	d, s := DotNorm(x, q)
	length := math.Sqrt(xx * yy)
	require.InDelta(t, xy, d, length*2e-6)
	require.InDelta(t, xx, s, xx*2e-6)
	c := float64(Cosine(x, q))
	var scores [2]float32
	CosineBatch(scores[:], []V{x, x}, q)
	if length == 0 {
		require.True(t, math.IsNaN(c))
		require.True(t, math.IsNaN(float64(scores[1])))
		return
	}
	require.InDelta(t, xy/length, c, 2e-6)
	require.InDelta(t, xy/length, scores[1], 2e-6)
}

func TestSearchUnits(t *testing.T) {
	t.Run("FP4", func(t *testing.T) { checkUnits(t, NewFP4(65), 0.5, 1) })
	t.Run("FP8", func(t *testing.T) { checkUnits(t, NewFP8(65), 0x1p-9, 9) })
	t.Run("FP16", func(t *testing.T) { checkUnits(t, NewFP16(65), 0x1p-24, 24) })
}

func checkUnits[V Vector](t *testing.T, x V, smallest float32, shift int) {
	var src, q [65]float32
	src[0], src[63], src[64] = smallest, smallest, smallest
	x.Encode(src[:])
	q[0] = float32(math.Ldexp(math.SmallestNonzeroFloat32, shift))
	d, s := DotNorm(x, q[:])
	require.Equal(t, float32(math.SmallestNonzeroFloat32), d)
	require.Equal(t, 3*smallest*smallest, s)
	for _, v := range []float32{math.Nextafter32(0x1p24, 0), 0x1p24, -0x1p24, math.MaxFloat32} {
		q[63], q[64] = v, -v/2
		d, s = DotNorm(x, q[:])
		require.Equal(t, smallest*(v/2), d)
		require.Equal(t, 3*smallest*smallest, s)
	}
}
