package floats

import (
	"encoding/binary"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func newMX(n, width int) mxBlocks {
	if width == 4 {
		return mxBlocks(NewMXFP4(n))
	}
	return mxBlocks(NewMXFP8(n))
}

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
		require.Equal(t, mixed, x.Dot32(z))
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

func TestMXEncoding(t *testing.T) {
	t.Run("E2M1", func(t *testing.T) { checkMX(t, 4) })
	t.Run("E4M3", func(t *testing.T) { checkMX(t, 8) })
}

// Reference policy uses real powers of two, independently of the
// integer bias and shift used by the encoders.
func referenceScale(peak float64, w int) int {
	if peak == 0 {
		return -127
	}
	_, exp := math.Frexp(peak)
	limit, emax := 7.25, 2
	if w == 8 {
		limit, emax = 464, 8
	}
	e := max(-127, exp-1-emax)
	if exp < 128 && peak > math.Ldexp(limit, e) {
		e++
	}
	return e
}

func checkMX(t *testing.T, w int) {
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
		e := referenceScale(peak, w)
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
	assert.Panics(t, func() { NewFP4(-1, nil) })
	assert.Panics(t, func() { NewFP4(3, []byte{1}) })
	assert.Panics(t, func() { NewFP4(0, nil).Dot(NewFP4(1, []byte{1})) })
	assert.Panics(t, func() { NewFP4(0, nil).Dot32([]float32{1}) })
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
		p := NewFP4(63, x.Data)
		p.Dot(p)
		p.Dot32(src[:63])
	}))
}

func TestInvalidStorage(t *testing.T) {
	assert.Panics(t, func() { NewFP4(-1) })
	assert.Panics(t, func() { NewMXFP4(-32) })
	assert.Panics(t, func() { (MXFP4{Data: make([]byte, 17), Scales: make([]E8M0, 1)}).Len() })
	assert.Panics(t, func() { (MXFP8{Data: make([]byte, 32)}).Len() })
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
				shift := referenceScale(peak, w)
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
// low/high nibble, all four scales in a group and an odd trailing block.
func TestMXDotLanes(t *testing.T) {
	for _, w := range []int{4, 8} {
		x, y := newMX(160, w), newMX(160, w)
		copy(x.Scales, []E8M0{125, 130, 122, 132, 127})
		copy(y.Scales, []E8M0{128, 125, 130, 129, 124})
		var q [160]float32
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

func TestMXDistanceBlocks(t *testing.T) {
	for _, w := range []int{4, 8} {
		x, y := newMX(96, w), newMX(96, w)
		for i := range x.Data {
			x.Data[i] = byte(i % 126)
			y.Data[i] = byte(128 + (i*13)%126)
		}
		copy(x.Scales, []E8M0{125, 131, 128})
		copy(y.Scales, []E8M0{129, 128, 124})
		var want float64
		for i := range 96 {
			a := x.element(i, w) * x.Scales[i/32].Float32()
			b := y.element(i, w) * y.Scales[i/32].Float32()
			d := float64(a) - float64(b)
			want += d * d
		}
		distance := func() float32 {
			if w == 4 {
				return MXFP4(x).DistanceSquared(MXFP4(y))
			}
			return MXFP8(x).DistanceSquared(MXFP8(y))
		}
		assert.Equal(t, float32(want), distance())
		y.Scales[1] = 255
		assert.True(t, math.IsNaN(float64(distance())))
	}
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

// A long prefix can have a float32 spacing larger than a tail product.
// Rounding at the SIMD boundary would drop all of the last 31 contributions.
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
		if got, want := x.Dot32(q), float32(mixed)*.5; got != want {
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

// A multiplier in {-1,0,+1} makes every unscaled 32-term dot exact even
// in float32. Its E8M0 scale is also representable as a float32 query.
// Keep the reference in float64 so extreme operand scales can cancel.
func FuzzMXDot(f *testing.F) {
	for _, n := range []int{1, 2, 3, 5, 8, 17} {
		raw := make([]byte, n*34)
		for i := range raw {
			raw[i] = byte(i*59 + 1)
		}
		f.Add(raw)
		raw[0], raw[1] = 254, 0
		f.Add(raw)
		raw[len(raw)-1] = 0xff
		f.Add(raw)
	}
	f.Fuzz(func(t *testing.T, raw []byte) {
		blocks := len(raw) / 34
		if blocks == 0 || blocks > 128 {
			return
		}
		n := blocks * 32
		for _, w := range []int{4, 8} {
			x, y := newMX(n, w), newMX(n, w)
			q := make([]float32, n)
			var want float64
			for b := range blocks {
				data := raw[b*34:][:34]
				x.Scales[b], y.Scales[b] = E8M0(data[0]), E8M0(data[1])
				copy(x.Data[b*4*w:], data[2:2+4*w])
				var sum float64
				for j := range 32 {
					i := 32*b + j
					k := int(data[2+(j+11)%32]%3) - 1
					if w == 4 {
						y.Data[i/2] |= New4(float32(k)).Bits() << uint(4*(i%2))
					} else {
						y.Data[i] = New8(float32(k)).Bits()
					}
					q[i] = float32(k) * y.Scales[b].Float32()
					sum += float64(x.element(i, w)) * float64(k)
				}
				if data[0] == 255 || data[1] == 255 {
					want = math.NaN()
				} else {
					want += math.Ldexp(sum, int(data[0])+int(data[1])-254)
				}
			}
			for _, got := range []float32{float32(x.dot(y, w)), float32(y.dot(x, w)), x.dot32(q, w)} {
				if got != float32(want) && !(math.IsNaN(want) && math.IsNaN(float64(got))) {
					t.Fatalf("MXFP%d got %g want %g", w, got, float32(want))
				}
			}
		}
	})
}

// A cancellation between the wide group and its tail must happen before
// adding the small residual. Combining the tail separately loses that term.
func TestMXDotOrder(t *testing.T) {
	for _, w := range []int{4, 8} {
		x, y := newMX(7*32, w), newMX(7*32, w)
		q := make([]float32, 7*32)
		x.Scales[3], x.Scales[4], x.Scales[5] = 254, 254, 127
		for i := range x.Scales {
			y.Scales[i] = 127
			sign := byte(0)
			q[i*32] = 1
			if i == 4 {
				sign = 1
				q[i*32] = -1
			}
			if w == 4 {
				x.Data[16*i] = 2
				y.Data[16*i] = 2 | sign<<3
			} else {
				x.Data[32*i] = 0x38
				y.Data[32*i] = 0x38 | sign<<7
			}
		}
		require.Equal(t, float64(1), x.dot(y, w))
		require.Equal(t, float32(1), x.dot32(q, w))
		for i := range x.Scales {
			prev := x.Scales[i]
			x.Scales[i] = 255
			require.True(t, math.IsNaN(x.dot(y, w)))
			require.True(t, math.IsNaN(y.dot(x, w)))
			require.True(t, math.IsNaN(float64(x.dot32(q, w))))
			x.Scales[i] = prev
		}
	}
}

// Both a product and an intermediate sum can overflow even when the
// exact result fits in float32. Exercise vector lanes and scalar tails.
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
			require.Equal(t, float32(1.5), x.Dot32(q))
		}
		q[1] = 0
		require.True(t, math.IsInf(float64(x.Dot32(q)), 1))
		q[0] = float32(math.Inf(-1))
		require.True(t, math.IsInf(float64(x.Dot32(q)), -1))
		q[1] = q[0]
		require.True(t, math.IsNaN(float64(x.Dot32(q))))
		q[0] = float32(math.NaN())
		require.True(t, math.IsNaN(float64(x.Dot32(q))))
	}
	x, q := NewFP4(64), make([]float32, 64)
	for i := range 4 {
		x.Set(16*i, 1)
		q[16*i] = math.MaxFloat32
	}
	q[32], q[48] = -math.MaxFloat32, -math.MaxFloat32
	require.Zero(t, x.Dot32(q))
}

// Compare packed bytes with exhaustive nearest-neighbor rounding, independent
// of the encoder's float32 bit arithmetic.
func TestMXThresholds(t *testing.T) {
	r := rand.New(rand.NewPCG(38, 99))
	for _, w := range []int{4, 8} {
		levels := []float64{0, .5, 1, 1.5, 2, 3, 4, 6}
		if w == 8 {
			levels = make([]float64, 127)
			for i := range levels {
				m := i % 8
				if i >= 8 {
					m += 8
				}
				levels[i] = math.Ldexp(float64(m), max(1, i/8)-10)
			}
		}
		x := newMX(32, w)
		var src [32]float32
		check := func(peak float32) {
			src[31] = -peak
			if w == 4 {
				MXFP4(x).Encode(src[:])
			} else {
				MXFP8(x).Encode(src[:])
			}
			e := referenceScale(float64(peak), w)
			require.Equal(t, E8M0(e+127), x.Scales[0])
			for i, v := range src {
				a := math.Ldexp(math.Abs(float64(v)), -e)
				best := 0
				for j, b := range levels {
					d := math.Abs(a - b)
					if d < math.Abs(a-levels[best]) || d == math.Abs(a-levels[best]) && j%2 == 0 {
						best = j
					}
				}
				if math.Signbit(float64(v)) {
					best |= 1 << (w - 1)
				}
				got := x.Data[i*w/8] >> (i * w % 8) & byte(1<<w-1)
				if got != byte(best) {
					t.Fatalf("MXFP%d peak %g value %g: got %x, want %x", w, peak, v, got, best)
				}
			}
		}
		for exp := range 255 {
			for _, frac := range []int{1, 0x67ffff, 0x680000, 0x680001, 0x7fffff, r.IntN(1 << 23)} {
				peak := math.Float32frombits(uint32(exp<<23 | frac))
				for i := range src {
					src[i] = peak * (2*r.Float32() - 1)
				}
				src[0] = math.Float32frombits(1 << 31)
				check(peak)
			}
		}
		for i := 1; i < len(levels); i++ {
			mid := float32((levels[i-1] + levels[i]) / 2)
			src = [32]float32{math.Nextafter32(mid, 0), mid, math.Nextafter32(mid, 512), -mid}
			check(float32(levels[len(levels)-1]))
		}
	}
}
