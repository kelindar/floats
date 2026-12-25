package floats

import (
	"encoding/binary"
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
		x, y := WrapFP4(a, n), WrapFP4(b, n)
		p, q := make([]Float4, n), make([]Float4, n)
		unpack4(p, a)
		unpack4(q, b)
		z := make([]float32, n)
		for i := range z {
			z[i] = float32(i%17) - 8
		}
		require.Equal(t, dot(p, q), x.Dot(y))
		require.Equal(t, dot32(p, z), x.Dot32(z))
	}
	var a, b [16]byte
	for i := range 16 {
		for j := range 16 {
			for k := range a {
				a[k] = byte(i * 17)
				b[k] = byte(j * 17)
			}
			assert.Equal(t, 32*Float4(i).Float32()*Float4(j).Float32(), WrapFP4(a[:], 32).Dot(WrapFP4(b[:], 32)))
		}
	}
}

func TestMXEncoding(t *testing.T) {
	t.Run("E2M1", func(t *testing.T) { checkMX(t, 4, 2) })
	t.Run("E4M3", func(t *testing.T) { checkMX(t, 8, 8) })
}

func checkMX(t *testing.T, w, emax int) {
	const blocks = 256
	r := rand.New(rand.NewPCG(12, 34))
	src := make([]float32, blocks*32)
	for b := range blocks {
		for i := range 32 {
			src[b*32+i] = float32(math.Ldexp(r.Float64()*2-1, b-128))
		}
	}
	x := MXFP4{make([]byte, blocks*w*4+1)[1:], make([]E8M0, blocks)}
	out := make([]float32, len(src)+1)
	out[len(src)] = 42
	if w == 4 {
		x.Encode(src)
		x.Decode(out)
	} else {
		MXFP8(x).Encode(src)
		MXFP8(x).Decode(out)
	}
	assert.Equal(t, float32(42), out[len(src)])
	for b := range blocks {
		values := src[b*32:][:32]
		var peak float64
		for _, v := range values {
			peak = max(peak, math.Abs(float64(v)))
		}
		_, exp := math.Frexp(peak)
		e := max(-127, exp-1-emax)
		require.Equal(t, E8M0(e+127), x.Scales[b])
		for i, v := range values {
			j := b*32 + i
			scaled := float32(math.Ldexp(float64(v), -e))
			var want float32
			if w == 4 {
				q := New4(scaled)
				require.Equal(t, q.Bits(), (x.Data[j/2]>>uint(4*(j%2)))&15)
				want = q.Float32()
			} else {
				q := New8(scaled)
				require.Equal(t, q.Bits(), x.Data[j])
				want = q.Float32()
			}
			require.Equal(t, math.Float32bits(float32(math.Ldexp(float64(want), e))), math.Float32bits(out[j]))
		}
	}
}

func TestMXDots(t *testing.T) {
	const n = 32 * 41
	r := rand.New(rand.NewPCG(22, 33))
	a, b := make([]float32, n), make([]float32, n)
	for i := range a {
		a[i] = float32(r.NormFloat64()) * float32(int(1)<<(uint(i/32)%6))
		b[i] = float32(r.NormFloat64()) * float32(int(1)<<(uint(i/32)%4))
	}
	for _, w := range []int{4, 8} {
		x := MXFP4{make([]byte, n*w/8), make([]E8M0, n/32)}
		y := MXFP4{make([]byte, n*w/8), make([]E8M0, n/32)}
		u, v := make([]float32, n), make([]float32, n)
		var dot, mixed float32
		if w == 4 {
			x.Encode(a)
			y.Encode(b)
			x.Decode(u)
			y.Decode(v)
			dot = x.Dot(y)
			mixed = x.Dot32(b)
		} else {
			p, q := MXFP8(x), MXFP8(y)
			p.Encode(a)
			q.Encode(b)
			p.Decode(u)
			q.Decode(v)
			dot = p.Dot(q)
			mixed = p.Dot32(b)
		}
		var want, query float64
		for i := range u {
			want += float64(u[i]) * float64(v[i])
			query += float64(u[i]) * float64(b[i])
		}
		assert.InDelta(t, want, dot, 0.001)
		assert.InDelta(t, query, mixed, 0.001)
	}
}

func TestMXSpecial(t *testing.T) {
	for i := range 255 {
		assert.Equal(t, float32(math.Ldexp(1, i-127)), E8M0(i).Float32())
	}
	assert.True(t, math.IsNaN(float64(E8M0(255).Float32())))
	var src, out [32]float32
	for _, w := range []int{4, 8} {
		x := mxBlocks{make([]byte, 4*w), make([]E8M0, 1)}
		y := mxBlocks{make([]byte, 4*w), make([]E8M0, 1)}
		clear(src[:])
		x.quantize(src[:], w)
		assert.Zero(t, x.Scales[0])
		for _, f := range []float32{float32(math.Inf(1)), float32(math.NaN())} {
			src[7] = f
			x.quantize(src[:], w)
			assert.Equal(t, E8M0(255), x.Scales[0])
			x.dequantize(out[:], w)
			for _, v := range out {
				assert.True(t, math.IsNaN(float64(v)))
			}
			assert.True(t, math.IsNaN(float64(x.dot(y, w))))
		}
		x.Scales[0], y.Scales[0] = 254, 0
		if w == 4 {
			x.Data[0] = 2
			y.Data[0] = 2
		} else {
			x.Data[0] = 56
			y.Data[0] = 56
		}
		assert.Equal(t, float64(1), x.dot(y, w))
		x.Scales[0] = 0
		if w == 4 {
			x.Data[0] = 7
		} else {
			x.Data[0] = 126
		}
		clear(src[:])
		src[0] = math.MaxFloat32
		want := float32(float64(x.element(0, w)) * float64(math.MaxFloat32) * 0x1p-127)
		assert.Equal(t, want, x.dot32(src[:], w))
	}
}

func TestMXBuffers(t *testing.T) {
	var empty MXFP4
	empty.Encode(nil)
	empty.Decode(nil)
	assert.Zero(t, empty.Dot(empty))
	assert.Zero(t, empty.Dot32(nil))
	assert.Panics(t, func() { WrapFP4(nil, -1) })
	assert.Panics(t, func() { WrapFP4([]byte{1}, 3) })
	assert.Panics(t, func() { WrapFP4(nil, 0).Dot(WrapFP4([]byte{1}, 1)) })
	assert.Panics(t, func() { WrapFP4(nil, 0).Dot32([]float32{1}) })
	x := MXFP4{make([]byte, 16), []E8M0{5}}
	assert.Panics(t, func() { x.Encode(make([]float32, 31)) })
	assert.Equal(t, E8M0(5), x.Scales[0])
	assert.Panics(t, func() { x.Decode(nil) })
	assert.Panics(t, func() { x.Dot(empty) })
	assert.Panics(t, func() { x.Dot32(nil) })
	assert.Panics(t, func() { MXFP8(x).Encode(make([]float32, 32)) })
}

func TestMXAllocations(t *testing.T) {
	var src, dst [64]float32
	x := MXFP4{make([]byte, 32), make([]E8M0, 2)}
	y := MXFP8{make([]byte, 64), make([]E8M0, 2)}
	assert.Zero(t, testing.AllocsPerRun(100, func() {
		x.Encode(src[:])
		x.Decode(dst[:])
		x.Dot(x)
		x.Dot32(src[:])
		y.Encode(src[:])
		y.Decode(dst[:])
		y.Dot(y)
		y.Dot32(src[:])
		p := WrapFP4(x.Data, 63)
		p.Dot(p)
		p.Dot32(src[:63])
	}))
}

func BenchmarkPacked(b *testing.B) {
	const n = 4096
	r := rand.New(rand.NewPCG(11, 20))
	a, c := make([]byte, n/2), make([]byte, n/2)
	for i := range a {
		a[i] = byte(r.Uint32())
		c[i] = byte(r.Uint32())
	}
	q := make([]float32, n)
	for i := range q {
		q[i] = float32(r.NormFloat64())
	}
	x, y := WrapFP4(a, n), WrapFP4(c, n)
	u, v := make([]Float4, n), make([]Float4, n)
	b.Run("Dot", func(b *testing.B) {
		for b.Loop() {
			x.Dot(y)
		}
	})
	b.Run("UnpackDot", func(b *testing.B) {
		for b.Loop() {
			unpack4(u, a)
			unpack4(v, c)
			dot(u, v)
		}
	})
	b.Run("Dot32", func(b *testing.B) {
		for b.Loop() {
			x.Dot32(q)
		}
	})
	b.Run("UnpackDot32", func(b *testing.B) {
		for b.Loop() {
			unpack4(u, a)
			dot32(u, q)
		}
	})
}

func TestInvalidStorage(t *testing.T) {
	assert.Panics(t, func() { NewFP4(-1) })
	assert.Panics(t, func() { NewMXFP4(-32) })
	assert.Panics(t, func() { WrapMXFP4(make([]byte, 17), make([]E8M0, 1)) })
	assert.Panics(t, func() { WrapMXFP8(make([]byte, 32), nil) })
	x := NewMXFP4(32)
	x.Data[0] = 0xab
	x.Scales[0] = 128
	assert.Panics(t, func() { x.Encode(make([]float32, 33)) })
	assert.Equal(t, byte(0xab), x.Data[0])
	assert.Equal(t, E8M0(128), x.Scales[0])
}

func TestNaNExtrema(t *testing.T) {
	for _, bits := range []byte{0x7f, 0xff} {
		x := NewMXFP8(32)
		x.Scales[0] = 127
		x.Data[7] = bits
		lo, hi := x.MinMax()
		assert.True(t, math.IsNaN(float64(lo)))
		assert.True(t, math.IsNaN(float64(hi)))
	}
}
func FuzzMX(f *testing.F) {
	f.Add(make([]byte, 128))
	f.Add([]byte{0, 0, 128, 127})
	for _, bits := range []uint32{1, 0x007fffff, 0x3f800000, 0x7f7fffff, 0x7fc00001} {
		data := make([]byte, 256)
		binary.LittleEndian.PutUint32(data[124:], bits)
		binary.LittleEndian.PutUint32(data[128:], 0x80000000)
		f.Add(data)
	}
	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) > 1024 {
			return
		}
		n := (len(data) + 127) / 128 * 32
		src, dst := make([]float32, n), make([]float32, n)
		for i := 0; i+4 <= len(data); i += 4 {
			src[i/4] = math.Float32frombits(binary.LittleEndian.Uint32(data[i:]))
		}
		for _, w := range []int{4, 8} {
			x := newMX(n, w)
			x.quantize(src, w)
			x.dequantize(dst, w)
			for b, e := range x.Scales {
				var peak float64
				for _, v := range src[b*32:][:32] {
					peak = max(peak, math.Abs(float64(v)))
				}
				if math.IsNaN(peak) || math.IsInf(peak, 0) {
					assert.Equal(t, E8M0(255), e)
					for _, v := range dst[b*32:][:32] {
						assert.True(t, math.IsNaN(float64(v)))
					}
					continue
				}
				_, exp := math.Frexp(peak)
				emax := 2
				if w == 8 {
					emax = 8
				}
				shift := max(-127, exp-1-emax)
				if peak == 0 {
					shift = -127
				}
				assert.Equal(t, E8M0(shift+127), e)
				for i := b * 32; i < (b+1)*32; i++ {
					v := float32(math.Ldexp(float64(src[i]), -shift))
					var q float32
					if w == 4 {
						q = New4(v).Float32()
					} else {
						q = New8(v).Float32()
					}
					assert.Equal(t, math.Float32bits(float32(math.Ldexp(float64(q), shift))), math.Float32bits(dst[i]))
				}
			}
		}
	})
}

// Cross every E8M0 scale with every element code. Reverse the second
// half of the FP4 block so each code appears in both nibble positions.
func TestMXDecodeCodes(t *testing.T) {
	x, y := NewMXFP4(32), NewMXFP8(256)
	for i := range x.Data {
		lo := 2 * i
		if i >= 8 {
			lo = 31 - lo
		}
		x.Data[i] = byte(lo | (lo^1)<<4)
	}
	for i := range y.Data {
		y.Data[i] = byte(i)
	}
	var dst [256]float32
	for e := range 256 {
		check := func(i int, v float32) {
			if e == 255 || math.IsNaN(float64(v)) {
				require.True(t, math.IsNaN(float64(dst[i])), "scale %d lane %d", e, i)
				return
			}
			want := float32(math.Ldexp(float64(v), e-127))
			require.Equal(t, math.Float32bits(want), math.Float32bits(dst[i]), "scale %d lane %d", e, i)
		}
		x.Scales[0] = E8M0(e)
		x.Decode(dst[:32])
		for i := range 32 {
			check(i, Float4(min(i, 31-i)).Float32())
		}
		for b := range y.Scales {
			y.Scales[b] = E8M0(e)
		}
		y.Decode(dst[:])
		for i := range dst {
			check(i, Float8(i).Float32())
		}
	}
}

// Move one nonzero query value through every SIMD lane, including the
// low/high nibble and 16-value boundaries. Use both halves of a scale pair.
func TestMXDotLanes(t *testing.T) {
	for _, w := range []int{4, 8} {
		x, y := newMX(64, w), newMX(64, w)
		x.Scales[0], x.Scales[1] = 125, 130
		y.Scales[0], y.Scales[1] = 128, 125
		var q [64]float32
		for code := 0; code < 1<<w; code++ {
			for i := range q {
				clear(x.Data)
				clear(y.Data)
				if w == 4 {
					shift := uint(4 * (i % 2))
					x.Data[i/2] = byte(code) << shift
					y.Data[i/2] = 2 << shift
				} else {
					x.Data[i] = byte(code)
					y.Data[i] = 0x38
				}
				q[i] = y.Scales[i/32].Float32()
				want := x.element(i, w) * x.Scales[i/32].Float32() * q[i]
				got, mixed := float32(x.dot(y, w)), x.dot32(q[:], w)
				if math.IsNaN(float64(want)) {
					require.True(t, math.IsNaN(float64(got)) && math.IsNaN(float64(mixed)))
				} else if got != want || mixed != want {
					t.Fatalf("MXFP%d code %x lane %d: Dot %g Dot32 %g want %g", w, code, i, got, mixed, want)
				}
				q[i] = 0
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
		for _, w := range []int{4, 8} {
			x, want := newMX(160, w), newMX(160, w)
			copy(x.Scales, []E8M0{0, 117, 135, 254, 255})
			for i := range x.Data {
				x.Data[i] = byte(i * 61)
			}
			var values [160]float32
			x.dequantize(values[:], w)
			for i, v := range values {
				values[i] = v * factor
			}
			want.quantize(values[:], w)
			if w == 4 {
				MXFP4(x).Scale(factor)
			} else {
				MXFP8(x).Scale(factor)
			}
			require.Equal(t, want, x)
		}
	}
}

func TestPackedDistanceLimit(t *testing.T) {
	x, y := NewFP4(1031), NewFP4(1031)
	for i := range x.data {
		x.data[i] = 0x77
		y.data[i] = 0xff
	}
	assert.Equal(t, float32(1031*144), x.DistanceSquared(y))
	assert.Equal(t, float32(1031*6), x.Sum())
}

func TestMXCosineBlocks(t *testing.T) {
	r := rand.New(rand.NewPCG(10, 44))
	for _, w := range []int{4, 8} {
		x, y := newMX(32*15, w), newMX(32*15, w)
		for i := range x.Data {
			x.Data[i], y.Data[i] = byte(r.Uint32()), byte(r.Uint32())
			if w == 8 {
				x.Data[i] &= 0xfe
				y.Data[i] &= 0xfe
			}
		}
		for i := range x.Scales {
			x.Scales[i] = E8M0(i * 18)
			y.Scales[i] = E8M0(i * 17)
		}
		want := similarity(x.dot(y, w), x.dot(x, w), y.dot(y, w))
		require.InDelta(t, want, x.cosine(y, w), 1e-6)
		x.Scales[5] = 255
		require.True(t, math.IsNaN(float64(x.cosine(y, w))))
		require.True(t, math.IsNaN(float64(y.cosine(x, w))))
	}
}

func TestSharedPayload(t *testing.T) {
	for _, w := range []int{4, 8} {
		x, y := newMX(96, w), newMX(96, w)
		copy(x.Scales, []E8M0{0, 129, 254})
		copy(y.Scales, []E8M0{254, 126, 0})
		for i := range x.Data {
			x.Data[i] = byte(i * 53)
		}
		copy(y.Data, x.Data)
		shared := mxBlocks{x.Data, y.Scales}
		want := x.dot(y, w)
		require.False(t, math.IsNaN(want))
		require.Equal(t, want, x.dot(shared, w))
		y.Scales[2] = 255
		require.True(t, math.IsNaN(x.dot(shared, w)))
		require.True(t, math.IsNaN(shared.dot(x, w)))
	}
}
