// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

package floats_test

import (
	"math"
	"testing"

	"github.com/kelindar/floats"
	"github.com/stretchr/testify/require"
)

func TestSimilarity(t *testing.T) {
	const n = 96
	x4, x8, x16 := floats.NewFP4(n), floats.NewFP8(n), floats.NewFP16(n)
	q4, q8 := floats.NewQ4(n), floats.NewQ8(n)
	checkOperands(t, x4)
	checkOperands(t, x8)
	checkOperands(t, x16)
	checkOperands(t, q4)
	checkOperands(t, q8)
	require.Panics(t, func() { q4.Cosine(floats.NewFP8(1)) })
	require.Panics(t, func() { x8.DotNorm(floats.NewQ4(0)) })
	require.Panics(t, func() { x16.Dot(floats.NewFP4(n - 1)) })
	require.True(t, math.IsNaN(float64(floats.NewQ8(0).Cosine(floats.NewFP4(0)))))
	// Exercise the concrete method surface in addition to generic callers.
	q := make([]float32, n)
	q[0] = 1
	for _, encode := range []func([]float32){x4.Encode, x8.Encode, x16.Encode, q4.Encode, q8.Encode} {
		encode(q)
	}
	require.Zero(t, testing.AllocsPerRun(10, func() {
		q4.Dot(q)
		q8.Dot(q)
		q4.Cosine(q)
		q8.Cosine(q)
		q4.DotNorm(q)
		q8.DotNorm(q)
		q4.Cosine(q8)
		q8.Dot(q4)
	}))
	require.Equal(t, float32(1), x4.Cosine(q8))
	require.Equal(t, float32(1), x8.Cosine(q))
	require.Equal(t, float32(1), x16.Cosine(x4))
	require.Equal(t, float32(1), q4.Cosine(x8))
	require.Equal(t, float32(1), q8.Cosine(x16))
	require.Equal(t, x4.Dot(q8), q8.Dot(x4))
	require.Equal(t, x16.Dot(q4), q4.Dot(x16))
	require.Equal(t, x8.Dot(q), float32(1))
	_, a := x4.DotNorm(q8)
	_, b := x8.DotNorm(x16)
	_, c := x16.DotNorm(q)
	_, d := q4.DotNorm(x8)
	_, e := q8.DotNorm(q4)
	require.Equal(t, []float32{1, 1, 1, q4.Dot(q4), q8.Dot(q8)}, []float32{a, b, c, d, e})
}

func checkOperands[X floats.Vector](t *testing.T, x X) {
	n := x.Len()
	a, b := make([]float32, n), make([]float32, n)
	for i := range a {
		a[i] = float32(math.Sin(float64(i)) * 4)
		b[i] = float32(math.Cos(float64(i)*0.93) * 2)
	}
	x.Encode(a)
	checkPair(t, x, floats.NewFP4(n), b)
	checkPair(t, x, floats.NewFP8(n), b)
	checkPair(t, x, floats.NewFP16(n), b)
	checkPair(t, x, floats.NewQ4(n), b)
	checkPair(t, x, floats.NewQ8(n), b)
}

func checkPair[X, Y floats.Vector](t *testing.T, x X, y Y, src []float32) {
	y.Encode(src)
	var xy, xx, yy float64
	for i := range src {
		a, b := float64(x.At(i)), float64(y.At(i))
		xy += a * b
		xx += a * a
		yy += b * b
	}
	d, n := floats.DotNorm(x, y)
	require.Equal(t, float32(xy), d)
	require.Equal(t, float32(xx), n)
	require.InDelta(t, xy, floats.Dot(x, y), 1e-5*math.Sqrt(xx*yy))
	require.InDelta(t, xy/math.Sqrt(xx*yy), floats.Cosine(x, y), 1e-6)
	require.Zero(t, testing.AllocsPerRun(10, func() { floats.Dot(x, y); floats.DotNorm(x, y); floats.Cosine(x, y) }))
}
