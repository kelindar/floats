// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

package floats

import (
	"encoding/binary"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	reference "github.com/x448/float16"
)

func TestConversions(t *testing.T) {
	r := rand.New(rand.NewPCG(42, 99))
	src := []float32{0, math.Float32frombits(1 << 31), float32(math.Inf(1)), float32(math.Inf(-1)), math.Float32frombits(0xff800001), 65520, .25, .75}
	for i := range 65536 {
		x := reference.Frombits(uint16(i)).Float32()
		src = append(src, x, math.Float32frombits(r.Uint32()), (x+reference.Frombits(uint16(i+1)).Float32())/2)
	}
	for i := range 17 {
		src = append(src, float32(i))
	}
	packed := NewFP4(len(src))
	packed.Encode(src)
	for i, v := range src {
		if math.Float32bits(packed.At(i)) != math.Float32bits(New4(v).Float32()) {
			t.Fatalf("FP4 input %g at %d", v, i)
		}
	}
	checkConversion(t, src, New8, Float8.Float32)
	half := func(x float32) Float16 { return Float16(reference.Fromfloat32(x)) }
	checkConversion(t, src, half, Float16.Float32)
	// Exercise the wide encoders with whole vectors and offset destinations.
	whole := src[:len(src)&^31]
	buf := make([]byte, SizeFP4(len(whole))+2)
	wide := NewFP4(whole, buf[1:])
	require.Equal(t, packed.Bytes()[:len(whole)/2], wide.Bytes())
	require.Zero(t, buf[len(buf)-1])
	checkConversion(t, whole, New8, Float8.Float32)
	checkConversion(t, src[:len(src)&^15], half, Float16.Float32)
	for n := 1; n <= 95; n++ {
		checkConversion(t, src[:n], half, Float16.Float32)
	}
}

func checkConversion[T scalar](t *testing.T, src []float32, narrow func(float32) T, widen func(T) float32) {
	t.Helper()
	values := make([]T, len(src)+2)
	out := make([]float32, len(src)+2)
	encode(values[1:len(src)+1], src)
	decode(out[1:], values[1:len(src)+1])
	for i, x := range src {
		want := narrow(x)
		if values[i+1] != want {
			require.Equalf(t, want, values[i+1], "encoding %g at %d", x, i)
		}
		got := math.Float32bits(out[i+1])
		if got != math.Float32bits(widen(want)) {
			require.Equalf(t, math.Float32bits(widen(want)), got, "decoding %d", want)
		}
	}
	assert.Zero(t, values[len(src)+1])
	assert.Zero(t, out[len(src)+1])
}

func TestBuffers(t *testing.T) {
	var dst [3]Float8
	assert.Panics(t, func() { encode(dst[:], make([]float32, 4)) })
	assert.Panics(t, func() { decode(nil, dst[:]) })
	assert.Panics(t, func() { dot(dst[:], nil) })
	x := NewFP4(3)
	x.Encode([]float32{1, -2, 6})
	assert.Equal(t, []byte{0xc2, 7}, x.Bytes())
	assert.Equal(t, float32(41), x.Dot(x))
	for n := range 34 {
		a, b := make([]Float16, n), make([]Float16, n)
		for i := range a {
			a[i] = New16(float32(i))
			b[i] = New16(-2)
		}
		assert.Equal(t, float32(-n*(n-1)), dot(a, b))
	}
}

func TestLayouts(t *testing.T) {
	// Independent reconstruction from exponent, fraction and bias.
	x := NewFP4(16, []byte{0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe})
	var out [16]float32
	x.Decode(out[:])
	checkLayout(t, out[:], 1, 1, 7)
	checkLayout(t, decodedCodes[Float8](256), 3, 7, 126)
	checkLayout(t, decodedCodes[Float16](65536), 10, 15, 0x7bff)
}

func decodedCodes[T scalar](n int) []float32 {
	values := make([]T, n)
	for i := range values {
		values[i] = T(i)
	}
	out := make([]float32, len(values))
	decode(out, values)
	return out
}

func checkLayout(t *testing.T, out []float32, frac, bias, max int) {
	t.Helper()
	sign := len(out) / 2
	for i, x := range out {
		mag := i & (sign - 1)
		if mag > max {
			if sign == 32768 {
				assert.Equal(t, math.Float32bits(reference.Frombits(uint16(i)).Float32()), math.Float32bits(x))
			} else {
				assert.True(t, math.IsNaN(float64(x)))
			}
			continue
		}
		exp := mag >> frac
		mant := mag & ((1 << frac) - 1)
		if exp == 0 {
			exp = 1
		} else {
			mant += 1 << frac
		}
		want := float32(math.Ldexp(float64(mant), exp-bias-frac))
		if i >= sign {
			want = -want
		}
		assert.Equal(t, math.Float32bits(want), math.Float32bits(x))
	}
}

func TestPackedEncodeTails(t *testing.T) {
	for n := 32; n < 96; n++ {
		src := make([]float32, n)
		want := make([]byte, SizeFP4(n))
		for i := range src {
			src[i] = float32(i%27-13) / 2
			want[i/2] |= New4(src[i]).Bits() << (4 * (i % 2))
		}
		buf := make([]byte, len(want)+2)
		for i := range buf {
			buf[i] = 0xff
		}
		v := NewFP4(src, buf[1:])
		require.Equal(t, want, v.Bytes(), "length %d", n)
		require.Equal(t, byte(0xff), buf[0])
		require.Equal(t, byte(0xff), buf[len(buf)-1])
	}
}

func TestVectorTails(t *testing.T) {
	t.Run("Float8", checkTails[Float8])
	t.Run("Float16", checkTails[Float16])
}

func checkTails[T scalar](t *testing.T) {
	t.Helper()
	for n := range 66 {
		// Use offset slices and sentinels on both sides of the output.
		src := make([]float32, n+1)
		a, b := make([]T, n+2), make([]T, n)
		decoded := make([]float32, n+2)
		a[0], a[n+1] = T(7), T(7)
		decoded[0], decoded[n+1] = 99, 99
		var want float32
		for i := range n {
			src[i+1] = float32(i%11-5) / 2
			b[i] = roundTo[T](float32(i%7 - 3))
			want += roundTo[T](src[i+1]).Float32() * b[i].Float32()
		}
		encode(a[1:n+1], src[1:])
		decode(decoded[1:], a[1:n+1])
		for i := range n {
			x := roundTo[T](src[i+1])
			assert.Equal(t, x, a[i+1])
			assert.Equal(t, x.Float32(), decoded[i+1])
		}
		assert.Equal(t, want, dot(a[1:n+1], b))
		assert.Equal(t, T(7), a[0])
		assert.Equal(t, T(7), a[n+1])
		assert.Equal(t, float32(99), decoded[0])
		assert.Equal(t, float32(99), decoded[n+1])
	}
}

func TestDotExtremes(t *testing.T) {
	var x [17]Float8
	for i := range x {
		x[i] = 1
	}
	assert.Equal(t, float32(17*0x1p-18), dot(x[:], x[:]))
	for i := range x {
		x[i] = 126
	}
	assert.Equal(t, float32(17*448*448), dot(x[:], x[:]))
	x[1] = 127
	assert.True(t, math.IsNaN(float64(dot(x[:], x[:]))))
}

func FuzzVectors(f *testing.F) {
	for _, n := range []int{0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129} {
		data := make([]byte, n)
		for i := range data {
			data[i] = byte(i*57 + 3)
		}
		f.Add(data)
	}
	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) > 2048 {
			return
		}
		n := len(data)
		a, b := make([]float32, n), make([]float32, n)
		for i, v := range data {
			a[i] = float32(int8(v)) / 16
			b[i] = float32(int8(data[n-1-i])) / 32
		}
		x, y := NewFP4(n), NewFP4(n)
		x.Encode(a)
		y.Encode(b)
		var want, mixed, distance, sum float32
		for i, v := range a {
			p, q := New4(v).Float32(), New4(b[i]).Float32()
			want += p * q
			mixed += p * b[i]
			distance += (p - q) * (p - q)
			sum += p
		}
		assert.Equal(t, want, x.Dot(y))
		assert.Equal(t, mixed, x.Dot(b))
		assert.Equal(t, distance, x.Quadrance(y))
		assert.Equal(t, sum, x.Sum())
		x.Decode(b)
		for i, v := range a {
			assert.Equal(t, math.Float32bits(New4(v).Float32()), math.Float32bits(b[i]))
		}
	})
}

// FuzzVectorConversion compares SIMD lanes and scalar tails with individual
// conversions. Check NaN classification because payload propagation varies.
func FuzzVectorConversion(f *testing.F) {
	for _, n := range []int{0, 1, 7, 8, 9, 31, 32, 33, 65} {
		data := make([]byte, n*4)
		seeds := [...]uint32{0x80000000, 1, 0x38800000, 0x7f800000, 0xff800001, 0x477ff000, 0x7f7fffff, 0x7fffffff}
		for i := range n {
			binary.LittleEndian.PutUint32(data[4*i:], seeds[i%len(seeds)])
		}
		f.Add(data)
	}
	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) > 4096 {
			return
		}
		n := len(data) / 4
		src, dst := make([]float32, n), make([]float32, n)
		for i := range src {
			src[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[4*i:]))
		}
		a, b, c := NewFP4(n), NewFP8(n), NewFP16(n)
		a.Encode(src)
		b.Encode(src)
		c.Encode(src)
		for _, w := range []int{4, 8, 16} {
			switch w {
			case 4:
				a.Decode(dst)
			case 8:
				b.Decode(dst)
			case 16:
				c.Decode(dst)
			}
			for i, v := range src {
				var want float32
				switch w {
				case 4:
					want = New4(v).Float32()
				case 8:
					want = New8(v).Float32()
				case 16:
					want = New16(v).Float32()
				}
				if math.IsNaN(float64(want)) && math.IsNaN(float64(dst[i])) {
					continue
				}
				if math.Float32bits(want) != math.Float32bits(dst[i]) {
					t.Fatalf("FP%d lane %d input %08x got %08x want %08x", w, i, math.Float32bits(v), math.Float32bits(dst[i]), math.Float32bits(want))
				}
			}
		}
	})
}
