package floats

import (
	"bytes"
	"encoding/binary"
	"hash/crc32"
	"math"
	"math/rand/v2"
	"sort"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestLMStorage(t *testing.T) {
	for _, n := range []int{0, 1, 2, 3, 32, 383} {
		assert.Equal(t, 4+(n+1)/2, SizeLMFP4(n))
		assert.Equal(t, 4+n, SizeLMFP8(n))
		raw := bytes.Repeat([]byte{0x57}, SizeLMFP8(n)+3)
		src := raw[1:]
		a, b := NewLMFP4(n, src), NewLMFP8(n, src)
		assert.Equal(t, n, a.Len())
		assert.Equal(t, n, b.Len())
		assert.Equal(t, (n+1)/2, cap(a.Bytes()))
		assert.Equal(t, n, cap(b.Bytes()))
		assert.Equal(t, bytes.Repeat([]byte{0x57}, len(raw)), raw)
		assert.Panics(t, func() { NewLMFP4(n, src[:SizeLMFP4(n)-1]) })
		assert.Panics(t, func() { NewLMFP8(n, src[:SizeLMFP8(n)-1]) })
		assert.Panics(t, func() { NewLMFP8(n, src, src) })
		assert.Panics(t, func() { a.At(n) })
		assert.Panics(t, func() { b.At(-1) })
		for _, x := range []lm{a.lm, b.lm} {
			x.Encode(make([]float32, n))
			assert.Zero(t, x.Norm())
			assert.Equal(t, byte(0x57), src[len(x.data)+4])
			assert.Equal(t, byte(0x57), raw[0])
			assert.True(t, math.IsNaN(float64(x.Cosine32(make([]float32, n)))))
		}
	}
	assert.Panics(t, func() { NewLMFP4(-1) })
	assert.Panics(t, func() { NewLMFP8(-1) })
	assert.Panics(t, func() { SizeLMFP8(math.MaxInt) })
	var z LMFP4
	z.Encode(nil)
	assert.True(t, z.EqualBits(NewLMFP4(0)))
	assert.Panics(t, func() { z.MinMax() })
	buf := []byte{0xf0, 0xab, 0, 0, 0, 0}
	x := NewLMFP4(3, buf)
	binary.LittleEndian.PutUint32(buf[2:], math.Float32bits(2))
	assert.Equal(t, 2*lmBook4[0], x.At(0))
	assert.Equal(t, 2*lmBook4[15], x.At(1))
	y := x.Clone()
	assert.True(t, x.EqualBits(y))
	x.Bytes()[1] ^= 0xf0
	assert.True(t, x.Equal(y))
	assert.False(t, x.EqualBits(y))
	x.Scale(-.5)
	assert.Equal(t, math.Float32bits(-1), binary.LittleEndian.Uint32(buf[2:]))
	assert.False(t, x.Equal(y))
	assert.False(t, x.EqualBits(NewLMFP4(2)))
	assert.False(t, x.Equal(NewLMFP4(2)))
	x.Encode([]float32{1, 2, 3})
	assert.Zero(t, x.Bytes()[1]>>4)
}

func TestLMSlice(t *testing.T) {
	a, b := NewLMFP4(7), NewLMFP8(7)
	src := []float32{-1, 2, 0, -3, 2, 4, 1}
	a.Encode(src)
	b.Encode(src)
	assert.Panics(t, func() { a.Slice(1, 2) })
	assert.Panics(t, func() { a.Slice(0, 3) })
	assert.Panics(t, func() { b.Slice(-1, 2) })
	assert.Panics(t, func() { b.Slice(2, 1) })
	assert.Panics(t, func() { a.Slice(0, 8) })
	assert.Zero(t, a.Slice(1, 1).Len())
	p, r := a.Slice(2, 7), b.Slice(1, 6)
	for i := range 5 {
		assert.Equal(t, a.At(i+2), p.At(i))
		assert.Equal(t, b.At(i+1), r.At(i))
	}
	before := a.Clone()
	assert.Panics(t, func() { p.Slice(0, 5).Scale(2) })
	assert.Panics(t, func() { p.Encode(src[:5]) })
	assert.Panics(t, func() { Convert(p, p.Clone()) })
	assert.Panics(t, func() { Convert(p, NewFP8(5)) })
	assert.Panics(t, func() { r.Slice(1, 4).Encode(src[:3]) })
	assert.True(t, before.EqualBits(a))
	a.Slice(0, 7).Scale(-1)
	assert.Equal(t, -before.At(2), p.At(0))
	r.Bytes()[0] ^= 255
	assert.Equal(t, r.At(0), b.At(1))
	z := r.Clone()
	assert.True(t, r.Equal(z))
	z.Encode(src[:5])
	assert.False(t, r.EqualBits(z))
	assert.False(t, r.Equal(z))
	t.Run("same storage, different lengths", func(t *testing.T) {
		assert.False(t, NewLMFP4(1).EqualBits(NewLMFP4(2)))
	})
}

func TestLMBinary(t *testing.T) {
	a, b := NewLMFP4(3), NewLMFP8(3)
	src := []float32{1, -4, 7}
	a.Encode(src)
	b.Encode(src)
	a.Bytes()[1] |= 0xa0
	u, err := a.MarshalBinary()
	require.NoError(t, err)
	v, err := b.MarshalBinary()
	require.NoError(t, err)
	assert.Equal(t, uint64(3), binary.LittleEndian.Uint64(u))
	assert.True(t, NewLMFP4(3, u[8:]).EqualBits(a))
	assert.True(t, NewLMFP8(3, v).EqualBits(b))
	var x LMFP4
	var y LMFP8
	require.NoError(t, x.UnmarshalBinary(u))
	require.NoError(t, y.UnmarshalBinary(v))
	clear(u)
	clear(v)
	require.Error(t, x.UnmarshalBinary(u[:11]))
	require.Error(t, x.UnmarshalBinary(u))
	binary.LittleEndian.PutUint64(u, math.MaxUint64)
	require.Error(t, x.UnmarshalBinary(u))
	require.Error(t, y.UnmarshalBinary(v[:3]))
	assert.True(t, x.EqualBits(a))
	assert.True(t, y.EqualBits(b))
}

func TestLMCodebooks(t *testing.T) {
	// The exact reconstruction levels are part of the wire format.
	var levels []byte
	for _, book := range [][]float32{lmBook4[:], lmBook8[:]} {
		for _, c := range book {
			levels = binary.LittleEndian.AppendUint32(levels, math.Float32bits(c))
		}
	}
	assert.Equal(t, uint32(0x650e5e20), crc32.ChecksumIEEE(levels))

	for _, x := range []lm{NewLMFP4(1).lm, NewLMFP8(1).lm} {
		book := x.book()
		cuts := lmCuts4[:]
		if x.w == 8 {
			cuts = lmCuts8[:]
		}
		assert.Equal(t, byte(len(book)/2-1), x.code(math.Float32frombits(1<<31)))
		for i, c := range book {
			assert.Equal(t, c, -book[len(book)-1-i])
			assert.Equal(t, byte(i), x.code(c))
		}
		for i, c := range cuts {
			assert.Less(t, book[i], c)
			assert.Less(t, c, book[i+1])
			assert.Equal(t, (book[i]+book[i+1])*.5, c)
			assert.Equal(t, byte(i), x.code(math.Nextafter32(c, -10)))
			assert.Equal(t, byte(i), x.code(c))
			assert.Equal(t, byte(i+1), x.code(math.Nextafter32(c, 10)))
		}
	}
}

func TestLMVectors(t *testing.T) {
	r := rand.New(rand.NewPCG(13, 22))
	for _, n := range []int{1, 3, 8, 15, 16, 17, 31, 32, 33, 95, 384, 769, 1536, 3072} {
		src, q := make([]float32, n), make([]float32, n)
		for i := range q {
			src[i] = float32(r.NormFloat64())
			q[i] = float32(r.NormFloat64())
		}
		a, b := NewLMFP4(n), NewLMFP8(n)
		a.Encode(src)
		b.Encode(src)
		c, d := a.Clone(), b.Clone()
		c.Encode(q)
		d.Encode(q)
		c.Scale(-2)
		d.Scale(-2)
		checkLM(t, a.lm, c.lm, src, q, a.Dot(c), a.Cosine(c), a.DistanceSquared(c))
		checkLM(t, b.lm, d.lm, src, q, b.Dot(d), b.Cosine(d), b.DistanceSquared(d))
	}
	for _, n := range []int{0, 17, 64, 385} {
		checkRows(t, NewLMFP4, n)
		checkRows(t, NewLMFP8, n)
	}
}

func checkLM(t *testing.T, x, y lm, src, q []float32, dot, cos, dist float32) {
	t.Helper()
	n := len(src)
	dst := make([]float32, n+1)
	dst[n] = 77
	x.Decode(dst)
	assert.Equal(t, float32(77), dst[n])
	var xx, yy, xy, xq, qq, dd, sum float64
	var peak float32
	var ss float64
	for _, v := range src {
		ss += float64(v) * float64(v)
		peak = max(peak, v, -v)
	}
	cuts, guard := lmCuts4[:], float32(5.5)
	if x.w == 8 {
		cuts, guard = lmCuts8[:], 4.6
	}
	scale := max(float32(math.Sqrt(ss/float64(n))), peak/guard)
	assert.Equal(t, scale, x.scale())
	lo, hi := dst[0], dst[0]
	for i, v := range x.All() {
		idx := sort.Search(len(cuts), func(j int) bool { return src[i]/scale <= cuts[j] })
		if v != x.book()[idx]*scale || v != x.At(i) || v != dst[i] {
			t.Fatalf("LM%d lane %d: %g, expected code %d", x.w, i, v, idx)
		}
		a, b, c := float64(v), float64(y.At(i)), float64(q[i])
		sum += a
		xx += a * a
		yy += b * b
		xy += a * b
		qq += c * c
		xq += a * c
		dd += (a - b) * (a - b)
		lo, hi = min(lo, v), max(hi, v)
	}
	for i := range x.All() {
		assert.Zero(t, i)
		break
	}
	l, h := x.MinMax()
	assert.Equal(t, lo, l)
	assert.Equal(t, hi, h)
	assert.Equal(t, float32(sum), x.Sum())
	assert.InDelta(t, xy, dot, 2e-6*math.Sqrt(xx*yy))
	assert.InDelta(t, xy/math.Sqrt(xx*yy), cos, 1e-6)
	assert.Equal(t, float32(dd), dist)
	assert.InDelta(t, xq, x.Dot32(q), 2e-6*math.Sqrt(xx*qq))
	p, s := x.DotNorm32(q)
	assert.InDelta(t, xq, p, 1e-6*math.Sqrt(xx*qq))
	assert.InDelta(t, xx, s, 1e-6*xx)
	assert.InDelta(t, xq/math.Sqrt(xx*qq), x.Cosine32(q), 1e-6)
	assert.InDelta(t, math.Sqrt(xx), x.Norm(), 1e-6*math.Sqrt(xx))
	y.Normalize(dst)
	for i := range n {
		if math.Abs(float64(dst[i])-float64(y.At(i))/math.Sqrt(yy)) > 2e-7 {
			t.Fatal("normalization mismatch")
		}
	}
}

func TestLMSpecial(t *testing.T) {
	for _, x := range []lm{NewLMFP4(33).lm, NewLMFP8(33).lm} {
		var src, dst [33]float32
		assert.Panics(t, func() { x.Encode(src[:1]) })
		assert.Panics(t, func() { x.Decode(dst[:2]) })
		assert.Panics(t, func() { x.Normalize(dst[:1]) })
		assert.Panics(t, func() { x.DotNorm32(src[:1]) })
		assert.Panics(t, func() { x.dot(lm{}) })
		dst[1] = 42
		x.Normalize(dst[:])
		assert.Equal(t, src, dst)
		for _, v := range []float32{float32(math.NaN()), float32(math.Inf(1)), float32(math.Inf(-1))} {
			src[0] = v
			x.Encode(src[:])
			assert.True(t, math.IsNaN(float64(x.At(2))))
			assert.True(t, math.IsNaN(float64(x.Cosine32(src[:]))))
			assert.False(t, x.equal(x))
			assert.Equal(t, make([]byte, len(x.data)), x.Bytes())
		}
		for _, v := range []float32{math.SmallestNonzeroFloat32, math.MaxFloat32, -math.MaxFloat32} {
			for i := range src {
				clear(src[:])
				for j := 0; j <= i; j++ {
					src[j] = v
				}
				x.Encode(src[:])
				assert.True(t, x.scale() > 0)
				x.Decode(dst[:])
				for _, d := range dst {
					assert.False(t, math.IsInf(float64(d), 0))
				}
			}
		}
		src = [33]float32{3}
		x.Encode(src[:])
		src[0] = math.MaxFloat32
		src[16] = -math.MaxFloat32
		x.Bytes()[16*x.w/8] = x.data[0]
		assert.Zero(t, x.Dot32(src[:]))
		src[0], src[32] = math.Float32frombits(0x7fc00001), math.Float32frombits(0x7fc00002)
		dot, norm2 := x.DotNorm32(src[:])
		assert.True(t, math.IsNaN(float64(dot)))
		assert.True(t, norm2 > 0)
		assert.True(t, math.IsNaN(float64(x.Dot32(src[:]))))
		assert.True(t, math.IsNaN(float64(x.Cosine32(src[:]))))
		x.Scale(float32(math.Inf(1)))
		assert.True(t, math.IsNaN(float64(x.cosine(x))))
	}
}

func TestLMSubnormals(t *testing.T) {
	for _, x := range []lm{NewLMFP4(33).lm, NewLMFP8(33).lm} {
		var src, dst [33]float32
		src[0] = math.SmallestNonzeroFloat32 * 3
		x.Encode(src[:])
		x.Decode(dst[:])
		assert.NotZero(t, dst[0])
		assert.Equal(t, dst[0], x.Norm())
		src[0] = math.MaxFloat32
		assert.Equal(t, dst[0]*src[0], x.Dot32(src[:]))
		assert.Equal(t, float32(1), x.Cosine32(src[:]))
		assert.Equal(t, float32(1), x.cosine(x))
		y := NewLMFP4(33).lm
		if x.w == 8 {
			y = NewLMFP8(33).lm
		}
		y.Encode(src[:])
		assert.InDelta(t, float64(dst[0])*float64(y.At(0)), y.dot(x), 1e-12)
		x.Normalize(dst[:])
		assert.Equal(t, float32(1), dst[0])
		x.setBits(1)
		for i := range x.data {
			x.data[i] = 0x77
			if x.w == 8 {
				x.data[i] = 127
			}
		}
		x.Normalize(dst[:])
		assert.Zero(t, dst)
	}
}

func TestLMAllocations(t *testing.T) {
	const n = 385
	raw := make([]byte, SizeLMFP8(n))
	buf := make([]byte, 0, n+12)
	a, b := NewLMFP4(n), NewLMFP8(n)
	src := make([]float32, n)
	src[0] = 2
	dst := make([]float32, n)
	assert.Zero(t, testing.AllocsPerRun(50, func() {
		x, y := NewLMFP4(n, raw), NewLMFP8(n, raw)
		x.Encode(src)
		Convert(a, x)
		a.Dot(x)
		a.Cosine(x)
		a.DistanceSquared(x)
		a.Equal(x)
		a.EqualBits(x)
		_, _ = a.AppendBinary(buf)
		y.Encode(src)
		Convert(b, y)
		b.Dot(y)
		b.Cosine(y)
		b.DistanceSquared(y)
		b.Equal(y)
		b.EqualBits(y)
		_, _ = b.AppendBinary(buf)
		for _, v := range []lm{a.lm, b.lm} {
			v.Decode(dst)
			v.Dot32(src)
			v.Cosine32(src)
			v.DotNorm32(src)
			v.Norm()
			v.Normalize(dst)
			v.Axpy(dst, 1)
			v.Scale(-1)
			v.MinMax()
			v.Sum()
			for i, f := range v.All() {
				dst[i] = f
			}
		}
	}))
}

func FuzzLM(f *testing.F) {
	f.Add([]byte{0x13, 0xf4, 0x81}, uint32(0x3f800000))
	f.Add(make([]byte, 257), uint32(1))
	f.Fuzz(func(t *testing.T, data []byte, bits uint32) {
		if len(data) > 4096 {
			return
		}
		a, b := NewLMFP4(len(data)), NewLMFP8(len(data))
		dst := make([]float32, len(data))
		for _, x := range []lm{a.lm, b.lm} {
			copy(x.data, data)
			x.setBits(bits)
			x.Decode(dst)
			for i, v := range dst {
				want := x.At(i)
				if math.IsNaN(float64(want)) {
					require.True(t, math.IsNaN(float64(v)))
				} else if math.Float32bits(v) != math.Float32bits(want) {
					require.Equal(t, want, v)
				}
			}
			x.Encode(dst)
			if x.w == 4 && len(data)%2 == 1 {
				assert.Zero(t, x.data[len(x.data)-1]>>4)
			}
		}
	})
}
