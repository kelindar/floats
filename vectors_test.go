package floats_test

import (
	"encoding/binary"
	"iter"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/kelindar/floats"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// Compile every vector against the same caller contract without introducing
// a runtime interface in the package.
type vector[V any] interface {
	Len() int
	At(int) float32
	All() iter.Seq2[int, float32]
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

func checkVector[V vector[V]](t *testing.T, newVector func(int, ...[]byte) V) {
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
	seq := x.All()
	for i, v := range seq {
		require.Equal(t, a[i], v)
		if i == 33 {
			break
		}
	}
	count := 0
	for i, v := range seq {
		require.Equal(t, count, i)
		require.Equal(t, a[i], v)
		count++
	}
	require.Equal(t, n, count)
	for range newVector(0).All() {
		t.Fatal("empty vector yielded a value")
	}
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
	assert.True(t, math.IsNaN(float64(empty.Cosine(empty))))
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

func TestBorrowedStorage(t *testing.T) {
	data := []byte{0xf2, 0x41}
	a := floats.NewFP4(3, data)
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
	b := floats.NewFP8(len(data), data)
	b.Set(1, 1)
	assert.Equal(t, byte(0x38), data[1])
	data[0] = 0x40
	assert.Equal(t, float32(2), b.At(0))
	words := make([]byte, 2)
	c := floats.NewFP16(1, words)
	c.Set(0, 1)
	assert.Equal(t, uint16(0x3c00), binary.NativeEndian.Uint16(words))
	binary.NativeEndian.PutUint16(words, 0xc000)
	assert.Equal(t, float32(-2), c.At(0))
	var buf [32]byte
	var buf8 [33]byte
	scales := []floats.E8M0{128}
	mx4 := floats.MXFP4{Data: buf[:16], Scales: scales}
	mx8 := floats.MXFP8{Data: buf[:], Scales: scales}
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
	assert.Panics(t, func() { floats.NewMXFP4(64, buf[:]) })
	assert.Panics(t, func() { floats.NewMXFP8(32, buf[:16]) })
	assert.Zero(t, testing.AllocsPerRun(100, func() {
		floats.NewFP4(3, data).Set(0, 1)
		floats.NewFP8(len(data), data).Set(0, 1)
		floats.NewFP16(1, words).Set(0, 1)
		floats.NewMXFP4(32, buf[:]).At(0)
		floats.NewMXFP8(32, buf8[:]).At(0)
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

func TestAll(t *testing.T) {
	data := []byte{0x18, 0xfa}
	x := floats.NewFP4(3, data)
	seq := x.All()
	x.Set(1, 2)
	var got []uint32
	for _, v := range seq {
		got = append(got, math.Float32bits(v))
	}
	assert.Equal(t, []uint32{1 << 31, math.Float32bits(2), math.Float32bits(-1)}, got)
	y := floats.NewMXFP8(64)
	y.Scales[0], y.Scales[1] = 0, 255
	for i := range y.Data {
		y.Data[i] = 0x38
	}
	for i, v := range y.All() {
		if i < 32 {
			require.Equal(t, float32(0x1p-127), v)
		} else {
			require.True(t, math.IsNaN(float64(v)))
		}
	}
	assert.Panics(t, func() { floats.MXFP4{Data: []byte{1}}.All() })
	assert.Panics(t, func() { floats.MXFP8{Data: []byte{1}}.All() })
	a, b, c := floats.NewFP8(32), floats.NewFP16(32), floats.NewMXFP4(32)
	var s float32
	assert.Zero(t, testing.AllocsPerRun(100, func() {
		for _, v := range x.All() {
			s += v
		}
		for _, v := range a.All() {
			s += v
		}
		for _, v := range b.All() {
			s += v
		}
		for _, v := range c.All() {
			s += v
		}
		for _, v := range y.All() {
			s += v
		}
	}))
	assert.True(t, math.IsNaN(float64(s)))
}

// Compare signed zeros by their bits. The unused high nibble and the
// bytes on either side of a borrowed view must not affect a reduction.
func TestPackedExtrema(t *testing.T) {
	for n := 1; n <= 97; n++ {
		data := make([]byte, (n+1)/2+2)
		data[0], data[len(data)-1] = 0x7f, 0x7f
		x := floats.NewFP4(n, data[1:])
		for code := range 16 {
			for i := range x.Bytes() {
				x.Bytes()[i] = byte(code * 17)
			}
			if n%2 != 0 {
				x.Bytes()[n/2] |= 0xf0
			}
			for _, i := range []int{0, n / 2, n - 1} {
				a, b := floats.FromBits4(byte(code)).Float32(), floats.FromBits4(byte(code^8)).Float32()
				x.Set(i, b)
				if n == 1 {
					a = b
				}
				lo, hi := x.MinMax()
				if math.Float32bits(lo) != math.Float32bits(min(a, b)) || math.Float32bits(hi) != math.Float32bits(max(a, b)) {
					t.Fatalf("n=%d lane=%d code=%x got [%g,%g]", n, i, code, lo, hi)
				}
				x.Set(i, a)
			}
		}
	}
}

func TestHalfExtrema(t *testing.T) {
	x := floats.NewFP16(33)
	for code := range 65536 {
		for i := range x {
			x[i] = floats.Float16(code)
		}
		v := x[0].Float32()
		lo, hi := x.MinMax()
		if math.IsNaN(float64(v)) {
			require.True(t, math.IsNaN(float64(lo)) && math.IsNaN(float64(hi)))
		} else if math.Float32bits(lo) != math.Float32bits(v) || math.Float32bits(hi) != math.Float32bits(v) {
			t.Fatalf("code %04x got [%g,%g] want %g", code, lo, hi, v)
		}
	}
	for _, n := range []int{8, 16, 24, 32, 33} {
		for i := range n {
			clear(x)
			x[i] = 0x8000
			lo, hi := x[:n].MinMax()
			require.Equal(t, uint32(1<<31), math.Float32bits(lo))
			require.Zero(t, math.Float32bits(hi))
			x[i] = 0xfc01
			lo, hi = x[:n].MinMax()
			require.True(t, math.IsNaN(float64(lo)) && math.IsNaN(float64(hi)))
		}
	}
}

func TestMXNormalization(t *testing.T) {
	a, b := floats.NewMXFP4(64), floats.NewMXFP8(64)
	for _, tc := range []struct {
		name               string
		data               []byte
		scales             []floats.E8M0
		normalize          func([]float32)
		positive, negative byte
	}{
		{"MXFP4", a.Data, a.Scales, a.Normalize, 7, 15},
		{"MXFP8", b.Data, b.Scales, b.Normalize, 126, 254},
	} {
		t.Run(tc.name, func(t *testing.T) {
			data, scales, normalize := tc.data, tc.scales, tc.normalize
			var dst [65]float32
			dst[64] = 42
			data[0] = tc.positive
			scales[0] = 254
			normalize(dst[:])
			assert.Equal(t, float32(1), dst[0])
			assert.Zero(t, dst[1])
			data[len(data)/2] = tc.negative
			scales[1] = 253
			normalize(dst[:])
			assert.InDelta(t, 2/math.Sqrt(5), dst[0], 1e-7)
			assert.InDelta(t, -1/math.Sqrt(5), dst[32], 1e-7)
			assert.Equal(t, float32(42), dst[64])
			before := dst
			assert.Panics(t, func() { normalize(dst[:63]) })
			assert.Equal(t, before, dst)
			// A float32 inverse would overflow for this subnormal block.
			data[0], data[len(data)/2] = 1, 0
			scales[0] = 0
			normalize(dst[:])
			assert.Equal(t, float32(1), dst[0])
			scales[0] = 255
			normalize(dst[:])
			for _, v := range dst[:64] {
				require.True(t, math.IsNaN(float64(v)))
			}
		})
	}
}
