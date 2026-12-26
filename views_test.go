package floats_test

import (
	"bytes"
	"encoding/binary"
	"math"
	"runtime"
	"testing"

	"github.com/kelindar/floats"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type vectorView[V any] interface {
	At(int) float32
	Len() int
	Encode([]float32)
	Slice(int, int) V
	Clone() V
	Bytes() []byte
	Equal(V) bool
	EqualBits(V) bool
}

func TestViews(t *testing.T) {
	t.Run("FP4", func(t *testing.T) { checkViews(t, floats.NewFP4, 16) })
	t.Run("FP8", func(t *testing.T) { checkViews(t, floats.NewFP8, 32) })
	t.Run("FP16", func(t *testing.T) { checkViews(t, floats.NewFP16, 64) })
	t.Run("MXFP4", func(t *testing.T) { checkViews(t, floats.NewMXFP4, 16) })
	t.Run("MXFP8", func(t *testing.T) { checkViews(t, floats.NewMXFP8, 32) })
}

func checkViews[V vectorView[V]](t *testing.T, makeVector func(int, ...[]byte) V, stride int) {
	x := makeVector(96)
	data := make([]float32, 96)
	for i := range data {
		data[i] = float32(i%6 + 1)
	}
	x.Encode(data)
	y := x.Clone()
	assert.True(t, x.Equal(y))
	assert.True(t, x.EqualBits(y))

	part := x.Slice(32, 64)
	require.Equal(t, 32, part.Len())
	require.Len(t, part.Bytes(), stride)
	assert.Equal(t, stride, cap(part.Bytes()))
	assert.Same(t, &x.Bytes()[stride], &part.Bytes()[0])
	clear(part.Bytes())
	assert.Equal(t, y.At(31), x.At(31))
	assert.Zero(t, x.At(32))
	assert.Zero(t, x.At(63))
	assert.Equal(t, y.At(64), x.At(64))
	assert.False(t, x.Equal(y))
	assert.False(t, x.EqualBits(y))
	assert.False(t, x.Equal(part))
	assert.False(t, x.EqualBits(part))
	assert.True(t, x.Slice(96, 96).Equal(makeVector(0)))
	assert.True(t, x.Slice(0, 0).EqualBits(makeVector(0)))
	assert.Panics(t, func() { x.Slice(-1, 0) })
	assert.Panics(t, func() { x.Slice(0, 128) })
	assert.Panics(t, func() { x.Slice(64, 32) })

	assert.Zero(t, testing.AllocsPerRun(100, func() {
		v := x.Slice(32, 64)
		v.Bytes()
		v.Equal(part)
		v.EqualBits(part)
	}))
}

func TestPackedView(t *testing.T) {
	x := floats.NewFP4(3, []byte{0x12, 0xa2})
	assert.Panics(t, func() { x.Slice(1, 2) })
	assert.Panics(t, func() { x.Slice(0, 1) })
	assert.Zero(t, x.Slice(1, 1).Len())
	tail := x.Slice(2, 3)
	require.Equal(t, 1, tail.Len())
	assert.Equal(t, float32(1), tail.At(0))
	clone := tail.Clone()
	require.Equal(t, []byte{0xa2}, clone.Bytes())
	tail.Encode([]float32{1})
	assert.Equal(t, []byte{0x12, 0x02}, x.Bytes())
	assert.True(t, tail.Equal(clone))
	assert.False(t, tail.EqualBits(clone))
	assert.False(t, tail.EqualBits(floats.NewFP4(2, tail.Bytes())))
	assert.True(t, floats.NewFP4(2, []byte{0x88}).Equal(floats.NewFP4(2)))
}

func TestWordViews(t *testing.T) {
	x := make(floats.FP16, 3, 8)
	y := make(floats.FP8, 3, 8)
	assert.Panics(t, func() { x.Slice(0, 4) })
	assert.Panics(t, func() { y.Slice(0, 4) })
	assert.Equal(t, 1, cap(x.Slice(1, 2)))
	assert.Equal(t, 1, cap(y.Slice(1, 2)))
	binary.NativeEndian.PutUint16(x.Bytes(), 0x3e00)
	assert.Equal(t, float32(1.5), x.At(0))
	assert.Nil(t, floats.FP16(nil).Bytes())
	assert.Nil(t, floats.FP8(nil).Bytes())
	assert.True(t, floats.FP8{0x80}.Equal(floats.FP8{0}))
	assert.True(t, floats.FP16{0x8000}.Equal(floats.FP16{0}))
	assert.False(t, floats.FP8{0x80}.EqualBits(floats.FP8{0}))
	assert.False(t, floats.FP16{0x8000}.EqualBits(floats.FP16{0}))
	assert.False(t, floats.FP8{0x7f}.Equal(floats.FP8{0x7f}))
	assert.False(t, floats.FP16{0x7e01}.Equal(floats.FP16{0x7e01}))
	assert.True(t, floats.FP8{0x7f}.EqualBits(floats.FP8{0x7f}))
	assert.True(t, floats.FP16{0x7e01}.EqualBits(floats.FP16{0x7e01}))
}

func TestScaledViews(t *testing.T) {
	x := floats.NewMXFP4(96)
	y := floats.NewMXFP8(96)
	assert.Panics(t, func() { x.Slice(1, 32) })
	assert.Panics(t, func() { y.Slice(32, 63) })
	a, b := x.Slice(32, 64), y.Slice(32, 64)
	assert.Equal(t, 1, cap(a.Scales))
	assert.Equal(t, 1, cap(b.Scales))
	a.Data[0], b.Data[0] = 2, 0x38
	a.Scales[0], b.Scales[0] = 128, 128
	assert.Equal(t, float32(2), x.At(32))
	assert.Equal(t, float32(2), y.At(32))
	c, d := a.Clone(), b.Clone()
	c.Scales[0], d.Scales[0] = 127, 127
	assert.False(t, a.EqualBits(c))
	assert.False(t, b.EqualBits(d))
	c.Data[0], d.Data[0] = 4, 0x40
	assert.True(t, a.Equal(c))
	assert.True(t, b.Equal(d))
	a.Scales[0], b.Scales[0] = 255, 255
	assert.False(t, a.Equal(a))
	assert.False(t, b.Equal(b))
	assert.True(t, a.EqualBits(a))
	assert.True(t, b.EqualBits(b))
	assert.Panics(t, func() { floats.MXFP4{Data: []byte{1}}.Bytes() })
	assert.Panics(t, func() { floats.MXFP8{Data: []byte{1}}.Clone() })
}

func TestEqualLanes(t *testing.T) {
	for n := 0; n <= 99; n++ {
		a := floats.NewFP4(n, make([]byte, (n+1)/2+1)[1:])
		b := a.Clone()
		c := floats.NewFP8(n + 1)[1:]
		d := c.Clone()
		e := floats.NewFP16(n + 1)[1:]
		f := e.Clone()
		for i := range n {
			b.Bytes()[i/2] |= 8 << uint(i%2*4)
			d[i] = 128
			f[i] = 0x8000
		}
		require.True(t, a.Equal(b) && c.Equal(d) && e.Equal(f))
		for i := range n {
			b.Set(i, -1)
			require.False(t, a.Equal(b))
			b.Set(i, 0)
			c[i], d[i] = 0xff, 0xff
			e[i], f[i] = 0x7c01, 0x7c01
			require.False(t, c.Equal(d))
			require.False(t, e.Equal(f))
			c[i], d[i] = 0, 0
			e[i], f[i] = 0xfc00, 0xfc00
			require.True(t, e.Equal(f))
			e[i], f[i] = 0, 0
		}
	}
}

func TestEqualScales(t *testing.T) {
	x, y := floats.NewMXFP4(96), floats.NewMXFP4(96)
	a, b := floats.NewMXFP8(96), floats.NewMXFP8(96)
	for i := range 32 {
		index := i + 32
		for _, scales := range [][2]floats.E8M0{{0, 0}, {0, 1}, {127, 128}, {252, 252}, {253, 253}, {246, 246}, {247, 247}, {254, 253}, {254, 254}, {255, 255}} {
			x.Scales[1], y.Scales[1] = scales[0], scales[1]
			a.Scales[1], b.Scales[1] = scales[0], scales[1]
			for code := range 256 {
				x.Data[index/2] = byte(code&15) << uint(i%2*4)
				y.Data[index/2] = byte(code>>4) << uint(i%2*4)
				a.Data[index] = byte(code)
				b.Data[index] = byte(code + 8)
				if x.Equal(y) != (x.At(index) == y.At(index)) || a.Equal(b) != (a.At(index) == b.At(index)) {
					t.Fatalf("lane %d scales %v code %#x", i, scales, code)
				}
			}
			a.Data[index] = 0xff
			b.Data[index] = 0xff
			require.False(t, a.Equal(b))
		}
		x.Data[index/2], y.Data[index/2], a.Data[index], b.Data[index] = 0, 0, 0, 0
	}
}

func TestBorrowFP16Bytes(t *testing.T) {
	assert.Nil(t, floats.NewFP16(0, nil))
	assert.Empty(t, floats.NewFP16(0, []byte{}))
	assert.Panics(t, func() { floats.NewFP16(2, make([]byte, 3)) })

	// Start with word-aligned storage, then exercise every SIMD alignment.
	step := 2
	if runtime.GOARCH == "amd64" || runtime.GOARCH == "arm64" {
		step = 1
	}
	const n = 65
	buf := floats.NewFP16(n + 33).Bytes()
	src := make([]float32, n)
	dst := make([]float32, n)
	for i := range src {
		src[i] = float32(i)
	}
	for offset := 0; offset < 64; offset += step {
		data := buf[offset : offset+2*n]
		x := floats.NewFP16(n, data)
		require.Len(t, x, n)
		assert.Equal(t, n, cap(x))
		assert.Same(t, &data[0], &x.Bytes()[0])
		binary.NativeEndian.PutUint16(data, 0x7c01)
		assert.Equal(t, floats.Float16(0x7c01), x[0])
		x.Encode(src)
		assert.Equal(t, x[n-1].Bits(), binary.NativeEndian.Uint16(data[2*n-2:]))
		x.Decode(dst)
		assert.Equal(t, src, dst)
		assert.Equal(t, float32(89440), x.Dot(x))
		assert.Equal(t, x.Dot(x), x.Dot32(src))
	}
	assert.Zero(t, testing.AllocsPerRun(100, func() {
		floats.NewFP16(n, buf)[0] = 1
	}))
}

func TestBorrowMXBytes(t *testing.T) {
	t.Run("MXFP4", func(t *testing.T) {
		checkMXBytes(t, 16, func(n int, buf []byte) ([]byte, []floats.E8M0) {
			v := floats.NewMXFP4(n, buf)
			return v.Data, v.Scales
		})
	})
	t.Run("MXFP8", func(t *testing.T) {
		checkMXBytes(t, 32, func(n int, buf []byte) ([]byte, []floats.E8M0) {
			v := floats.NewMXFP8(n, buf)
			return v.Data, v.Scales
		})
	})
}

func checkMXBytes(t *testing.T, stride int, borrow func(int, []byte) ([]byte, []floats.E8M0)) {
	t.Helper()
	data, scales := borrow(0, nil)
	assert.Nil(t, data)
	assert.Nil(t, scales)
	for n := 1; n <= stride; n++ {
		assert.Panics(t, func() { borrow(32, make([]byte, n)) })
	}
	size := 2 * stride
	buf := make([]byte, size+4)[1 : size+3]
	buf[size], buf[size+1] = 127, 255
	data, scales = borrow(64, buf)
	require.Len(t, data, size)
	require.Len(t, scales, 2)
	assert.Equal(t, size, cap(data))
	assert.Equal(t, 2, cap(scales))
	assert.Same(t, &buf[0], &data[0])
	assert.Equal(t, []floats.E8M0{127, 255}, scales)
	scales[0] = 128
	assert.Equal(t, byte(128), buf[size])
	buf[size+1] = 0
	assert.Zero(t, scales[1])
	assert.Zero(t, testing.AllocsPerRun(100, func() {
		data, scales = borrow(64, buf)
	}))
}

func TestStorageSizes(t *testing.T) {
	t.Run("FP4", func(t *testing.T) {
		checkStorage(t, floats.NewFP4, floats.SizeFP4, 65, 33)
		assert.Equal(t, math.MaxInt/2+1, floats.SizeFP4(math.MaxInt))
	})
	t.Run("FP8", func(t *testing.T) {
		checkStorage(t, floats.NewFP8, floats.SizeFP8, 65, 65)
		assert.Equal(t, math.MaxInt, floats.SizeFP8(math.MaxInt))
	})
	t.Run("FP16", func(t *testing.T) {
		checkStorage(t, floats.NewFP16, floats.SizeFP16, 65, 130)
		assert.Equal(t, math.MaxInt-1, floats.SizeFP16(math.MaxInt/2))
		assert.Panics(t, func() { floats.SizeFP16(math.MaxInt/2 + 1) })
	})
	t.Run("MXFP4", func(t *testing.T) {
		checkStorage(t, floats.NewMXFP4, floats.SizeMXFP4, 64, 34)
		assert.Equal(t, math.MaxInt/32*17, floats.SizeMXFP4(math.MaxInt/32*32))
		assert.Panics(t, func() { floats.SizeMXFP4(33) })
	})
	t.Run("MXFP8", func(t *testing.T) {
		checkStorage(t, floats.NewMXFP8, floats.SizeMXFP8, 64, 66)
		assert.Equal(t, math.MaxInt/33*33, floats.SizeMXFP8(math.MaxInt/33*32))
		assert.Panics(t, func() { floats.SizeMXFP8((math.MaxInt/33 + 1) * 32) })
		assert.Panics(t, func() { floats.SizeMXFP8(31) })
	})
}

func checkStorage[V vectorView[V]](t *testing.T, newVector func(int, ...[]byte) V, size func(int) int, n, want int) {
	t.Helper()
	require.Equal(t, want, size(n))
	assert.Zero(t, size(0))
	assert.Zero(t, newVector(0, nil).Len())
	assert.Panics(t, func() { size(-1) })
	assert.Panics(t, func() { newVector(-1) })
	assert.Panics(t, func() { newVector(n, nil) })
	buf := bytes.Repeat([]byte{0x7f}, want+1)
	assert.Panics(t, func() { newVector(n, buf[:want-1]) })
	assert.Panics(t, func() { newVector(n, buf, buf) })
	x := newVector(n, buf)
	require.Equal(t, n, x.Len())
	assert.Equal(t, bytes.Repeat([]byte{0x7f}, want+1), buf)
	assert.Same(t, &buf[0], &x.Bytes()[0])
	assert.Equal(t, len(x.Bytes()), cap(x.Bytes()))
	x.Encode(make([]float32, n))
	assert.Equal(t, make([]byte, want), buf[:want])
	assert.Equal(t, byte(0x7f), buf[want])
	assert.True(t, x.EqualBits(newVector(n)))
}
