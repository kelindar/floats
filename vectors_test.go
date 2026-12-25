package floats_test

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/kelindar/floats"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	reference "github.com/x448/float16"
)

// Compile every vector against the same caller contract without introducing
// a runtime interface in the package.
type vector[V any] interface {
	Len() int
	At(int) float32
	Encode([]float32)
	Decode([]float32)
	Dot(V) float32
	Dot32([]float32) float32
	Cosine(V) float32
	DistanceSquared(V) float32
	Norm() float32
	Sum() float32
	MinMax() (float32, float32)
	Normalize([]float32)
	Scale(float32)
}

func TestVectors(t *testing.T) {
	t.Run("FP4", func(t *testing.T) { checkVector(t, floats.NewFP4) })
	t.Run("FP8", func(t *testing.T) { checkVector(t, floats.NewFP8) })
	t.Run("FP16", func(t *testing.T) { checkVector(t, floats.NewFP16) })
	t.Run("MXFP4", func(t *testing.T) { checkVector(t, floats.NewMXFP4) })
	t.Run("MXFP8", func(t *testing.T) { checkVector(t, floats.NewMXFP8) })
}

func checkVector[V vector[V]](t *testing.T, newVector func(int) V) {
	const n = 96
	x, y := newVector(n), newVector(n)
	require.Equal(t, n, x.Len())
	assert.Zero(t, x.Norm())
	assert.True(t, math.IsNaN(float64(x.Cosine(y))))
	a, b := make([]float32, n), make([]float32, n)
	for i := range a {
		a[i] = float32(i%7 - 3)
		b[i] = float32(i%3 - 1)
	}
	x.Encode(a)
	y.Encode(b)
	out := make([]float32, n+1)
	out[n] = 42
	x.Decode(out)
	require.Equal(t, a, out[:n])
	var xy, xx, yy, s, d float64
	for i := range a {
		require.Equal(t, a[i], x.At(i))
		p, q := float64(a[i]), float64(b[i])
		xy += p * q
		xx += p * p
		yy += q * q
		s += p
		d += (p - q) * (p - q)
	}
	assert.Equal(t, float32(xy), x.Dot(y))
	assert.Equal(t, float32(xy), x.Dot32(b))
	assert.Equal(t, float32(s), x.Sum())
	assert.Equal(t, float32(d), x.DistanceSquared(y))
	assert.InDelta(t, math.Sqrt(xx), x.Norm(), 1e-6)
	assert.InDelta(t, xy/math.Sqrt(xx*yy), x.Cosine(y), 1e-6)
	lo, hi := x.MinMax()
	assert.Equal(t, float32(-3), lo)
	assert.Equal(t, float32(3), hi)
	x.Normalize(out)
	for i, v := range a {
		assert.InDelta(t, float64(v)/math.Sqrt(xx), out[i], 1e-6)
	}
	assert.Equal(t, float32(42), out[n])
	x.Scale(-2)
	for i, v := range a {
		assert.Equal(t, -2*v, x.At(i))
	}
	empty := newVector(0)
	empty.Encode(nil)
	empty.Decode(nil)
	empty.Normalize(nil)
	empty.Scale(1)
	assert.Zero(t, empty.Sum())
	assert.Zero(t, empty.Dot(empty))
	assert.Panics(t, func() { empty.MinMax() })
	assert.Panics(t, func() { x.At(-1) })
	assert.Panics(t, func() { x.At(n) })
	assert.Panics(t, func() { x.Dot(empty) })
	assert.Panics(t, func() { x.Dot32(nil) })
	assert.Panics(t, func() { x.Cosine(empty) })
	assert.Panics(t, func() { x.DistanceSquared(empty) })
	assert.Panics(t, func() { x.Encode(a[:n-1]) })
	assert.Panics(t, func() { x.Decode(out[:n-1]) })
	assert.Panics(t, func() { x.Normalize(out[:n-1]) })
	assert.Equal(t, -2*a[0], x.At(0))
	assert.Zero(t, testing.AllocsPerRun(50, func() {
		x.Encode(a)
		x.Decode(out)
		x.At(0)
		x.Dot(y)
		x.Dot32(b)
		x.Cosine(y)
		x.DistanceSquared(y)
		x.MinMax()
		x.Sum()
		x.Norm()
		x.Scale(-1)
		x.Normalize(out)
	}))
}

func TestWrapping(t *testing.T) {
	data := []byte{0xf2, 0x41}
	a := floats.WrapFP4(data, 3)
	a.Set(0, -1)
	assert.Equal(t, byte(0xfa), data[0])
	a.Set(1, 2)
	assert.Equal(t, byte(0x4a), data[0])
	assert.Panics(t, func() { a.Set(3, 0) })
	assert.Panics(t, func() { a.At(3) })
	a.Encode([]float32{1, -2, 6})
	assert.Equal(t, []byte{0xc2, 7}, data)
	a.Bytes()[0] = 0
	assert.Zero(t, data[0])
	b := floats.WrapFP8(data)
	b.Set(1, 1)
	assert.Equal(t, byte(0x38), data[1])
	data[0] = 0x40
	assert.Equal(t, float32(2), b.At(0))
	words := []uint16{0}
	c := floats.WrapFP16(words)
	c.Set(0, 1)
	assert.Equal(t, uint16(0x3c00), words[0])
	words[0] = 0xc000
	assert.Equal(t, float32(-2), c.At(0))
	var buf [32]byte
	scales := []floats.E8M0{128}
	mx4 := floats.WrapMXFP4(buf[:16], scales)
	mx8 := floats.WrapMXFP8(buf[:], scales)
	buf[0] = 2
	assert.Equal(t, float32(2), mx4.At(0))
	buf[0] = 0x38
	scales[0] = 126
	assert.Equal(t, float32(.5), mx8.At(0))
	var src [32]float32
	src[0] = 8
	mx4.Encode(src[:])
	assert.Equal(t, byte(6), buf[0])
	assert.Equal(t, floats.E8M0(128), scales[0])
	mx8.Encode(src[:])
	assert.Equal(t, byte(0x78), buf[0])
	assert.Equal(t, floats.E8M0(122), scales[0])
	assert.Panics(t, func() { floats.NewMXFP4(31) })
	assert.Panics(t, func() { floats.NewMXFP8(33) })
	assert.Panics(t, func() { floats.WrapMXFP4(buf[:], scales) })
	assert.Panics(t, func() { floats.WrapMXFP8(buf[:16], scales) })
	assert.Zero(t, testing.AllocsPerRun(100, func() {
		floats.WrapFP4(data, 3).Set(0, 1)
		floats.WrapFP8(data).Set(0, 1)
		floats.WrapFP16(words).Set(0, 1)
		floats.WrapMXFP4(buf[:16], scales).At(0)
		floats.WrapMXFP8(buf[:], scales).At(0)
	}))
}

func TestPackedConversion(t *testing.T) {
	r := rand.New(rand.NewPCG(4, 22))
	for n := 0; n < 100; n++ {
		src := make([]float32, n)
		for i := range src {
			src[i] = math.Float32frombits(r.Uint32())
		}
		x := floats.NewFP4(n)
		require.Len(t, x.Bytes(), (n+1)/2)
		x.Encode(src)
		out := make([]float32, n)
		x.Decode(out)
		for i, v := range out {
			want := floats.New4(src[i]).Float32()
			require.Equal(t, math.Float32bits(want), math.Float32bits(v))
			require.Equal(t, want, x.At(i))
		}
		if n%2 != 0 {
			assert.Zero(t, x.Bytes()[n/2]&0xf0)
		}
	}
}

func BenchmarkVectors(b *testing.B) {
	const n = 4096
	a, q := make([]float32, n), make([]float32, n)
	r := rand.New(rand.NewPCG(11, 12))
	for i := range a {
		a[i] = float32(r.NormFloat64())
		q[i] = float32(r.NormFloat64())
	}
	b.Run("FP4", func(b *testing.B) { benchVector(b, floats.NewFP4, a, q) })
	b.Run("FP8", func(b *testing.B) { benchVector(b, floats.NewFP8, a, q) })
	b.Run("FP16", func(b *testing.B) { benchVector(b, floats.NewFP16, a, q) })
	b.Run("MXFP4", func(b *testing.B) { benchVector(b, floats.NewMXFP4, a, q) })
	b.Run("MXFP8", func(b *testing.B) { benchVector(b, floats.NewMXFP8, a, q) })
	ref := make([]reference.Float16, n)
	dst := make([]float32, n)
	for i, v := range a {
		ref[i] = reference.Fromfloat32(v)
	}
	b.Run("x448/Encode", func(b *testing.B) {
		for b.Loop() {
			for i, v := range a {
				ref[i] = reference.Fromfloat32(v)
			}
		}
	})
	b.Run("x448/Decode", func(b *testing.B) {
		for b.Loop() {
			for i, v := range ref {
				dst[i] = v.Float32()
			}
		}
	})
}

func benchVector[V vector[V]](b *testing.B, newVector func(int) V, a, q []float32) {
	x, y := newVector(len(a)), newVector(len(q))
	x.Encode(a)
	y.Encode(q)
	out := make([]float32, len(a))
	b.Run("Encode", func(b *testing.B) {
		for b.Loop() {
			x.Encode(a)
		}
	})
	b.Run("Decode", func(b *testing.B) {
		for b.Loop() {
			x.Decode(out)
		}
	})
	b.Run("Dot", func(b *testing.B) {
		for b.Loop() {
			x.Dot(y)
		}
	})
	b.Run("Dot32", func(b *testing.B) {
		for b.Loop() {
			x.Dot32(q)
		}
	})
	b.Run("Sum", func(b *testing.B) {
		for b.Loop() {
			x.Sum()
		}
	})
	b.Run("MinMax", func(b *testing.B) {
		for b.Loop() {
			x.MinMax()
		}
	})
	b.Run("Norm", func(b *testing.B) {
		for b.Loop() {
			x.Norm()
		}
	})
	b.Run("Cosine", func(b *testing.B) {
		for b.Loop() {
			x.Cosine(y)
		}
	})
	b.Run("DistanceSquared", func(b *testing.B) {
		for b.Loop() {
			x.DistanceSquared(y)
		}
	})
	b.Run("Normalize", func(b *testing.B) {
		for b.Loop() {
			x.Normalize(out)
		}
	})
	b.Run("Scale", func(b *testing.B) {
		for b.Loop() {
			x.Scale(-1)
		}
	})
}

func TestVectorExtremes(t *testing.T) {
	for _, f := range []float32{0x1p-100, 0x1p100} {
		var input, out [32]float32
		input[0] = f
		x := floats.NewMXFP4(32)
		y := floats.NewMXFP8(32)
		x.Encode(input[:])
		y.Encode(input[:])
		assert.Equal(t, f, x.Norm())
		assert.Equal(t, f, y.Norm())
		assert.Equal(t, float32(1), x.Cosine(x))
		assert.Equal(t, float32(1), y.Cosine(y))
		x.Normalize(out[:])
		assert.Equal(t, float32(1), out[0])
		y.Normalize(out[:])
		assert.Equal(t, float32(1), out[0])
	}
	x := floats.NewMXFP8(32)
	x.Scales[0] = 255
	lo, hi := x.MinMax()
	assert.True(t, math.IsNaN(float64(lo)) && math.IsNaN(float64(hi)))
	assert.True(t, math.IsNaN(float64(x.Sum())))
	for n := 1; n < 49; n++ {
		a := floats.NewFP4(n)
		b := floats.NewFP4(n)
		a.Set(n-1, -2)
		assert.Equal(t, float32(-2), a.Sum())
		assert.Equal(t, float32(4), a.DistanceSquared(b))
		lo, _ := a.MinMax()
		assert.Equal(t, float32(-2), lo)
	}
}

func TestScalarBits(t *testing.T) {
	assert.Equal(t, floats.New4(-1), floats.FromBits4(0xf2).Neg())
	assert.Equal(t, floats.New8(-1), floats.FromBits8(0x38).Neg())
	assert.Equal(t, floats.New16(-1), floats.FromBits16(0x3c00).Neg())
	assert.True(t, floats.New4(0).Neg().IsZero())
	assert.True(t, floats.New8(0).Neg().IsZero())
	assert.True(t, floats.New16(0).Neg().IsZero())
	assert.False(t, floats.New4(6).IsInf(0))
	assert.False(t, floats.New8(448).IsInf(0))
}
