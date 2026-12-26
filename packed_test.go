// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

package floats

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestPackedDots(t *testing.T) {
	r := rand.New(rand.NewPCG(52, 38))
	for n := range 130 {
		a, b := make([]byte, (n+1)/2+1)[1:], make([]byte, (n+1)/2+1)[1:]
		for i := range a {
			a[i] = byte(r.Uint32())
			b[i] = byte(r.Uint32())
		}
		x, y := NewFP4(n, a), NewFP4(n, b)
		var want, mixed float32
		z := make([]float32, n)
		for i := range z {
			z[i] = float32(i%17) - 8
			shift := uint(i % 2 * 4)
			p := FromBits4(a[i/2] >> shift).Float32()
			want += p * FromBits4(b[i/2]>>shift).Float32()
			mixed += p * z[i]
		}
		require.Equal(t, want, x.Dot(y))
		require.Equal(t, mixed, x.Dot(z))
	}
	var a, b [112]byte
	for i := range 16 {
		for j := range 16 {
			for k := range a {
				a[k] = byte(i * 17)
				b[k] = byte(j * 17)
			}
			for _, n := range []int{32, 64, 96, 128, 224} {
				assert.Equal(t, float32(n)*Float4(i).Float32()*Float4(j).Float32(), NewFP4(n, a[:]).Dot(NewFP4(n, b[:])))
			}
		}
	}
}

func TestCompactScale(t *testing.T) {
	for _, factor := range []float32{-1.3, 0, math.Float32frombits(1), math.MaxFloat32, float32(math.Inf(-1)), float32(math.NaN())} {
		for _, n := range []int{1, 7, 31, 32, 33, 95, 128} {
			x, want := NewFP4(n), NewFP4(n)
			for i := range x.data {
				x.data[i] = byte(i * 37)
			}
			values := make([]float32, n)
			for i, v := range x.All() {
				values[i] = v * factor
			}
			want.Encode(values)
			x.Scale(factor)
			require.Equal(t, want.Bytes(), x.Bytes())
			x.Normalize(values)
		}
	}
}

func TestPackedDistanceLimit(t *testing.T) {
	// Cross the SIMD accumulator flush with maximum-magnitude differences.
	for _, n := range []int{1031, 1<<18 - 1, 1 << 18, 1<<18 + 107} {
		x, y := NewFP4(n), NewFP4(n)
		for i := range x.data {
			x.data[i] = 0x77
			y.data[i] = 0xff
		}
		assert.Equal(t, float32(n*144), x.DistanceSquared(y))
		assert.Equal(t, float32(n*6), x.Sum())
	}
}

func TestPackedDotChunks(t *testing.T) {
	for _, n := range []int{32, 64, 95, 2016, 2047, 2048, 2049, 2080, 4096, 4097, 1<<20 + 31} {
		x, y := NewFP4(n), NewFP4(n)
		for i := range x.Bytes() {
			x.Bytes()[i] = 0x77
			y.Bytes()[i] = 0xff
		}
		require.Equal(t, float32(n*36), x.Dot(x))
		require.Equal(t, float32(-n*36), x.Dot(y))
		for i := n &^ 31; i < n; i++ {
			x.Set(i, .5)
			y.Set(i, -.5)
		}
		want := float32(float64(n&^31)*36 + float64(n&31)*.25)
		require.Equal(t, want, x.Dot(x))
		require.Equal(t, -want, x.Dot(y))
	}
}

// Compare raw storage against exact half-unit arithmetic, including padding
// bytes, overlapping read-only slices and the last non-vectorized elements.
func FuzzPackedDot(f *testing.F) {
	for _, n := range []int{0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 1023, 1024, 1025, 2049} {
		raw := make([]byte, n+1)
		for i := range raw {
			raw[i] = byte(i*173 + 19)
		}
		f.Add(raw, false)
		f.Add(raw, true)
	}
	f.Fuzz(func(t *testing.T, raw []byte, odd bool) {
		if len(raw) < 1 || len(raw) > 8193 {
			return
		}
		n := 2 * (len(raw) - 1)
		if odd && n > 0 {
			n--
		}
		x, y := NewFP4(n, raw), NewFP4(n, raw[1:])
		// Bounded integer queries make every partial sum exact in float32,
		// regardless of the number of SIMD lanes or the reduction order.
		q := make([]float32, n)
		var xy, xx, mixed int64
		for i := range n {
			a, b := int64(x.At(i)*2), int64(y.At(i)*2)
			xy += a * b
			xx += a * a
			k := int64(raw[(i+7)%len(raw)]&15) - 8
			q[i] = float32(k)
			mixed += a * k
		}
		if got, want := x.Dot(q), float32(mixed)*.5; got != want {
			t.Fatalf("n=%d mixed=%g want %g", n, got, want)
		}
		if got, want := x.Dot(y), float32(xy)*.25; got != want {
			t.Fatalf("n=%d dot=%g want %g", n, got, want)
		}
		if got, want := x.Dot(x), float32(xx)*.25; got != want {
			t.Fatalf("n=%d squares=%g want %g", n, got, want)
		}
	})
}

func TestPackedDot32Overflow(t *testing.T) {
	for _, n := range []int{3, 8, 16, 24, 32, 33, 63, 64, 96, 769, 4096} {
		x, q := NewFP4(n), make([]float32, n)
		// The residual can precede, separate or follow the canceling pair.
		for _, order := range [][3]int{{1, n - 1, 0}, {0, n - 1, 1}, {0, 1, n - 1}} {
			a, b, c := order[0], order[1], order[2]
			x.Set(a, 6)
			x.Set(b, -6)
			x.Set(c, .5)
			q[a], q[b], q[c] = math.MaxFloat32, math.MaxFloat32, 3
			require.Equal(t, float32(1.5), x.Dot(q))
		}
		q[1] = 0
		require.True(t, math.IsInf(float64(x.Dot(q)), 1))
		q[0] = float32(math.Inf(-1))
		require.True(t, math.IsInf(float64(x.Dot(q)), -1))
		q[1] = q[0]
		require.True(t, math.IsNaN(float64(x.Dot(q))))
		q[0] = float32(math.NaN())
		require.True(t, math.IsNaN(float64(x.Dot(q))))
	}
	x, q := NewFP4(64), make([]float32, 64)
	for i := range 4 {
		x.Set(16*i, 1)
		q[16*i] = math.MaxFloat32
	}
	q[32], q[48] = -math.MaxFloat32, -math.MaxFloat32
	require.Zero(t, x.Dot(q))
}
