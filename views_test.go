// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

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
}

func TestViews(t *testing.T) {
	t.Run("FP4", func(t *testing.T) { checkViews(t, floats.NewFP4, 16) })
	t.Run("FP8", func(t *testing.T) { checkViews(t, floats.NewFP8, 32) })
	t.Run("FP16", func(t *testing.T) { checkViews(t, floats.NewFP16, 64) })
	t.Run("FP32", func(t *testing.T) {
		checkViews(t, floats.NewFP32, 128)
		checkStorage(t, floats.NewFP32, floats.NewFP32, floats.SizeFP32, 65, 260)
	})
	t.Run("Q4", func(t *testing.T) { checkViews(t, floats.NewQ4, 18) })
	t.Run("Q8", func(t *testing.T) { checkViews(t, floats.NewQ8, 34) })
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
	assert.True(t, bytes.Equal(x.Bytes(), y.Bytes()))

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
	assert.False(t, bytes.Equal(x.Bytes(), y.Bytes()))
	assert.False(t, x.Equal(part))
	assert.False(t, bytes.Equal(x.Bytes(), part.Bytes()))
	assert.True(t, x.Slice(96, 96).Equal(makeVector(0)))
	assert.True(t, bytes.Equal(x.Slice(0, 0).Bytes(), makeVector(0).Bytes()))
	assert.Panics(t, func() { x.Slice(-1, 0) })
	assert.Panics(t, func() { x.Slice(0, 128) })
	assert.Panics(t, func() { x.Slice(64, 32) })

	assert.Zero(t, testing.AllocsPerRun(100, func() {
		v := x.Slice(32, 64)
		v.Bytes()
		v.Equal(part)
		bytes.Equal(v.Bytes(), part.Bytes())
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
	assert.False(t, bytes.Equal(tail.Bytes(), clone.Bytes()))
	assert.NotEqual(t, tail.Len(), floats.NewFP4(2, tail.Bytes()).Len())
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
	assert.False(t, bytes.Equal(floats.FP8{0x80}.Bytes(), floats.FP8{0}.Bytes()))
	assert.False(t, bytes.Equal(floats.FP16{0x8000}.Bytes(), floats.FP16{0}.Bytes()))
	assert.False(t, floats.FP8{0x7f}.Equal(floats.FP8{0x7f}))
	assert.False(t, floats.FP16{0x7e01}.Equal(floats.FP16{0x7e01}))
	assert.True(t, bytes.Equal(floats.FP8{0x7f}.Bytes(), floats.FP8{0x7f}.Bytes()))
	assert.True(t, bytes.Equal(floats.FP16{0x7e01}.Bytes(), floats.FP16{0x7e01}.Bytes()))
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

func TestBorrowFP16Bytes(t *testing.T) {
	assert.Nil(t, floats.NewFP16(0, nil))
	assert.Empty(t, floats.NewFP16(0, []byte{}))
	assert.NotNil(t, floats.NewFP16(0, make([]byte, 1)[1:]))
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
		assert.Equal(t, x.Dot(x), x.Dot(src))
	}
	assert.Zero(t, testing.AllocsPerRun(100, func() {
		floats.NewFP16(n, buf)[0] = 1
	}))
}

func TestStorageSizes(t *testing.T) {
	t.Run("FP4", func(t *testing.T) {
		checkStorage(t, floats.NewFP4, floats.NewFP4, floats.SizeFP4, 65, 33)
		assert.Equal(t, math.MaxInt/2+1, floats.SizeFP4(math.MaxInt))
	})
	t.Run("FP8", func(t *testing.T) {
		checkStorage(t, floats.NewFP8, floats.NewFP8, floats.SizeFP8, 65, 65)
		assert.Equal(t, math.MaxInt, floats.SizeFP8(math.MaxInt))
	})
	t.Run("FP16", func(t *testing.T) {
		checkStorage(t, floats.NewFP16, floats.NewFP16, floats.SizeFP16, 65, 130)
		assert.Equal(t, math.MaxInt-1, floats.SizeFP16(math.MaxInt/2))
		assert.Panics(t, func() { floats.SizeFP16(math.MaxInt/2 + 1) })
	})
	t.Run("Q4", func(t *testing.T) {
		checkStorage(t, floats.NewQ4, floats.NewQ4, floats.SizeQ4, 64, 36)
		assert.Equal(t, math.MaxInt/32*18, floats.SizeQ4(math.MaxInt/32*32))
		assert.Panics(t, func() { floats.SizeQ4(33) })
		assert.Panics(t, func() { floats.NewQ4(make([]float32, 33)) })
	})
	t.Run("Q8", func(t *testing.T) {
		checkStorage(t, floats.NewQ8, floats.NewQ8, floats.SizeQ8, 64, 68)
		assert.Equal(t, math.MaxInt/34*34, floats.SizeQ8(math.MaxInt/34*32))
		assert.Panics(t, func() { floats.SizeQ8((math.MaxInt/34 + 1) * 32) })
		assert.Panics(t, func() { floats.SizeQ8(31) })
		assert.Panics(t, func() { floats.NewQ8(make([]float32, 31)) })
	})
}

func checkStorage[V vectorView[V]](t *testing.T, newVector func(int, ...[]byte) V, fromValues func([]float32, ...[]byte) V, size func(int) int, n, want int) {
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
	expected := newVector(n)
	expected.Encode(make([]float32, n))
	assert.Equal(t, expected.Bytes(), buf[:want])
	assert.Equal(t, byte(0x7f), buf[want])
	assert.True(t, x.Equal(newVector(n)))

	values := make([]float32, n)
	for i := range values {
		values[i] = float32(i%13-6) / 2
	}
	expected.Encode(values)
	assert.Zero(t, fromValues(nil).Len())
	assert.Equal(t, expected.Bytes(), fromValues(values).Bytes())
	assert.Panics(t, func() { fromValues(values, buf[:want-1]) })
	assert.Panics(t, func() { fromValues(values, buf, buf) })
	assert.Equal(t, byte(0x7f), buf[want])
	encoded := fromValues(values, buf)
	require.Equal(t, n, encoded.Len())
	assert.Equal(t, want, cap(encoded.Bytes()))
	assert.Same(t, &buf[0], &encoded.Bytes()[0])
	assert.Equal(t, expected.Bytes(), x.Bytes())
	assert.Equal(t, byte(0x7f), buf[want])
}

func TestConstructorAllocs(t *testing.T) {
	values := make([]float32, 768)
	buf := make([]byte, floats.SizeFP16(len(values)))
	require.Zero(t, testing.AllocsPerRun(100, func() {
		floats.NewFP4(values, buf)
		floats.NewFP8(values, buf)
		floats.NewFP16(values, buf)
		floats.NewQ4(values, buf)
		floats.NewQ8(values, buf)
	}))
}
