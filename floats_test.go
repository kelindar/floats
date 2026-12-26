// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

package floats

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	reference "github.com/x448/float16"
)

func TestBinary16(t *testing.T) {
	for i := range 65536 {
		x := FromBits16(uint16(i))
		r := reference.Frombits(uint16(i))
		assert.Equal(t, r.Bits(), x.Bits())
		assert.Equal(t, math.Float32bits(r.Float32()), math.Float32bits(x.Float32()))
		assert.Equal(t, r.IsNaN(), x.IsNaN())
		assert.Equal(t, r.IsInf(0), x.IsInf(0))
		assert.Equal(t, r.IsFinite(), x.IsFinite())
		assert.Equal(t, r.Signbit(), x.Signbit())
	}
}

func TestRounding(t *testing.T) {
	for _, tc := range []struct {
		name   string
		max    int
		decode func(int) float32
		encode func(float32) int
	}{
		{"E2M1", 7, func(i int) float32 { return Float4(i).Float32() }, func(x float32) int { return int(New4(x)) }},
		{"E4M3", 126, func(i int) float32 { return Float8(i).Float32() }, func(x float32) int { return int(New8(x)) }},
		{"binary16", 31743, func(i int) float32 { return Float16(i).Float32() }, func(x float32) int { return int(New16(x)) }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			for i := range tc.max {
				mid := (tc.decode(i) + tc.decode(i+1)) / 2
				assert.Equal(t, i, tc.encode(math.Nextafter32(mid, 0)))
				assert.Equal(t, i+i%2, tc.encode(mid))
				assert.Equal(t, i+1, tc.encode(math.Nextafter32(mid, 65536)))
			}
		})
	}
	assert.Equal(t, Float16(0x7c00), New16(65520))
	assert.Equal(t, Float4(7), New4(100))
	assert.Equal(t, Float8(126), New8(500))
	assert.Equal(t, float32(448), Float8(126).Float32())
	assert.Equal(t, float32(0.001953125), Float8(1).Float32())
	assert.Equal(t, Float4(0), New4(float32(math.NaN())))
	assert.True(t, New8(float32(math.NaN())).IsNaN())
}

func TestNew(t *testing.T) {
	for _, x := range []float32{0, -1.25, 1.75, 450, 65520, float32(math.NaN()), float32(math.Inf(-1))} {
		assert.Equal(t, New8(x), roundTo[Float8](x))
		assert.Equal(t, New16(x), roundTo[Float16](x))
	}
}

func TestScalarString(t *testing.T) {
	assert.Equal(t, "-0", FromBits4(8).String())
	assert.Equal(t, "1.5", New8(1.5).String())
	assert.Equal(t, "-Inf", FromBits16(0xfc00).String())
}

func BenchmarkScalar(b *testing.B) {
	for _, tc := range []struct {
		name string
		x    float32
	}{
		{"normal", math.Pi}, {"NaN", float32(math.NaN())}, {"tiny", math.Float32frombits(0x007fffff)}, {"subnormal", 0x1p-20}, {"overflow", 1e6},
	} {
		b.Run(tc.name+"/encode/floats", func(b *testing.B) {
			for b.Loop() {
				New16(tc.x)
			}
		})
		b.Run(tc.name+"/encode/x448", func(b *testing.B) {
			for b.Loop() {
				reference.Fromfloat32(tc.x)
			}
		})
		h := New16(tc.x)
		r := reference.Float16(h)
		b.Run(tc.name+"/decode/floats", func(b *testing.B) {
			for b.Loop() {
				h.Float32()
			}
		})
		b.Run(tc.name+"/decode/x448", func(b *testing.B) {
			for b.Loop() {
				r.Float32()
			}
		})
	}
	b.Run("string/floats", func(b *testing.B) {
		x := New16(math.Pi)
		for b.Loop() {
			_ = x.String()
		}
	})
	b.Run("string/x448", func(b *testing.B) {
		x := reference.Fromfloat32(math.Pi)
		for b.Loop() {
			_ = x.String()
		}
	})
}

func TestClassifications(t *testing.T) {
	for i := range 256 {
		a, b := FromBits4(byte(i)), FromBits8(byte(i))
		assert.Equal(t, i&8 != 0, a.Signbit())
		assert.True(t, a.IsFinite())
		assert.False(t, a.IsNaN())
		assert.Equal(t, i&7 == 0, a.IsZero())
		assert.Equal(t, i&128 != 0, b.Signbit())
		assert.Equal(t, i&127 != 127, b.IsFinite())
		assert.Equal(t, i&127 == 127, b.IsNaN())
		assert.Equal(t, i&127 == 0, b.IsZero())
	}
	for _, bits := range []uint16{0, 0x8000, 1, 0x7bff, 0x7c00, 0xfc00, 0x7c01, 0xffff} {
		x := FromBits16(bits)
		assert.Equal(t, bits&0x7fff == 0, x.IsZero())
		for _, sign := range []int{-7, 0, 3} {
			assert.Equal(t, math.IsInf(float64(x.Float32()), sign), x.IsInf(sign))
		}
	}
}

// nearest searches the positive representable values independently of the
// encoder's bit shifts and rounding bias.
func nearest(x float32, values []float32) int {
	lo, hi := 0, len(values)-1
	for lo < hi {
		mid := (lo + hi) / 2
		boundary := (values[mid] + values[mid+1]) / 2
		if x < boundary || x == boundary && mid%2 == 0 {
			hi = mid
		} else {
			lo = mid + 1
		}
	}
	return lo
}

func FuzzScalar(f *testing.F) {
	var table4 [8]float32
	var table8 [127]float32
	for i := range table4 {
		table4[i] = Float4(i).Float32()
	}
	for i := range table8 {
		table8[i] = Float8(i).Float32()
	}
	for _, bits := range []uint32{0, 1, 1 << 31, 0x007fffff, 0x33000000, 0x38800000, 0x3c800000, 0x40a00000, 0x43e00000, 0x477ff000, 0x7f800000, 0x7f800001, 0xffffffff} {
		f.Add(bits)
	}
	f.Fuzz(func(t *testing.T, bits uint32) {
		x := math.Float32frombits(bits)
		a := math.Float32frombits(bits & 0x7fffffff)
		q4, q8 := 0, 127
		if !math.IsNaN(float64(x)) {
			q4 = nearest(a, table4[:])
			q8 = nearest(a, table8[:])
		}
		assert.Equal(t, Float4(q4)|Float4(bits>>31)<<3, New4(x))
		assert.Equal(t, Float8(q8)|Float8(bits>>31)<<7, New8(x))
		assert.Equal(t, Float16(reference.Fromfloat32(x)), New16(x))
	})
}
