// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

package floats

import (
	"math"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestFP32(t *testing.T) {
	require.Panics(t, func() { SizeFP32(-1) })
	require.Panics(t, func() { SizeFP32(math.MaxInt/4 + 1) })
	require.Nil(t, NewFP32(0, nil))
	require.NotNil(t, NewFP32(0))
	src := []float32{3, 4, 0}
	x := NewFP32(src)
	FP32(src).Set(0, 1)
	require.Equal(t, float32(3), x.At(0))
	require.Equal(t, float32(5), x.Norm())
	require.Equal(t, float32(7), x.Sum())
	require.Equal(t, float32(19), x.Dot(src))
	require.Equal(t, float32(4), x.Quadrance(src))
	require.Equal(t, float32(1), x.Cosine(x))
	d, n := x.DotNorm(src)
	require.Equal(t, float32(19), d)
	require.Equal(t, float32(25), n)
	for i, v := range x.All() {
		require.Equal(t, x[i], v)
	}
	for range x.All() {
		break
	}
	require.Panics(t, func() { x.Dot(src[:1]) })
	require.Panics(t, func() { x.Encode(nil) })
	require.Panics(t, func() { x.Decode(nil) })
	require.Panics(t, func() { x.Normalize(nil) })
	require.Panics(t, func() { FP32{}.MinMax() })
	require.Error(t, x.UnmarshalBinary([]byte{1, 2, 3}))
	require.Equal(t, FP32{3, 4, 0}, x)
	for _, size := range []int{1, 7, 8, 9, 15, 16, 17, 31, 32, 63, 512, 513} {
		v := NewFP32(size, make([]byte, 4*size+1)[1:])
		dst := make([]float32, size+1)
		dst[0], dst[size] = 1, 2
		v.Normalize(dst)
		require.Zero(t, dst[0])
		require.Equal(t, float32(2), dst[size])
		for _, a := range []float32{math.SmallestNonzeroFloat32, math.MaxFloat32, -1} {
			clear(v)
			v[0] = a
			require.Equal(t, float32(1), v.Cosine(v))
			v.Normalize(v)
			require.Equal(t, float32(math.Copysign(1, float64(a))), v[0])
		}
		for i := range v {
			v[i] = float32(i + 1)
		}
		v.Scale(-2)
		require.Equal(t, float32(-size*(size+1)), v.Sum())
		lo, hi := v.MinMax()
		require.Equal(t, float32(-2*size), lo)
		require.Equal(t, float32(-2), hi)
		v.Normalize(dst)
		require.InDelta(t, 1, FP32(dst[:size]).Norm(), 1e-6)
		require.Zero(t, testing.AllocsPerRun(10, func() {
			v.Normalize(dst)
			v.Scale(1)
			v.MinMax()
			v.Sum()
			v.Equal(v)
			v.Axpy(dst[:size], 1)
		}))
		clear(v)
		v[0] = math.Float32frombits(1 << 31)
		require.True(t, v.Equal(NewFP32(size)))
		lo, hi = v.MinMax()
		require.True(t, math.Signbit(float64(lo)))
		require.Equal(t, size == 1, math.Signbit(float64(hi)))
		v[0] = math.Float32frombits(0xff800001)
		require.False(t, v.Equal(v))
		lo, hi = v.MinMax()
		require.True(t, math.IsNaN(float64(lo)) && math.IsNaN(float64(hi)))
		v[0] = math.Float32frombits(0x7fc00001)
		lo, hi = v.MinMax()
		require.True(t, math.IsNaN(float64(lo)) && math.IsNaN(float64(hi)))
	}
}

func TestFP32Bits(t *testing.T) {
	src := FP32{math.Float32frombits(0x80000000), math.Float32frombits(0xff800001)}
	data, err := src.MarshalBinary()
	require.NoError(t, err)
	require.Equal(t, []byte{0, 0, 0, 128, 1, 0, 128, 255}, data)
	var dst FP32
	require.NoError(t, dst.UnmarshalBinary(data))
	require.Equal(t, src.Bytes(), dst.Bytes())
	buf := make([]byte, SizeFP32(len(src)))
	require.Zero(t, testing.AllocsPerRun(10, func() { Convert(NewFP32(len(src), buf), src) }))
	require.Equal(t, src.Bytes(), buf)
}
