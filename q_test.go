// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

package floats

import (
	"bytes"
	"encoding/binary"
	"math"
	"math/rand/v2"
	"os"
	"testing"

	"github.com/kelindar/floats/internal/ggml"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestGGML(t *testing.T) {
	// The fixture comes from GGML itself. Its block sizes and order are
	// deliberately independent of this package's size calculations.
	const blocks, n = 32, 32 * 32
	raw, err := os.ReadFile("testdata/ggml/blocks.bin")
	require.NoError(t, err)
	require.Len(t, raw, blocks*(18+34)+3*4*n)
	src := make([]float32, n)
	_, err = binary.Decode(raw, binary.LittleEndian, src)
	require.NoError(t, err)
	payload := raw[4*n : 4*n+blocks*(18+34)]
	decoded := raw[4*n+len(payload):]
	var output []byte
	for _, w := range []int{4, 8} {
		stride := 2 + 4*w
		want := payload[:blocks*stride]
		payload = payload[len(want):]
		expected := make([]float32, n)
		_, err = binary.Decode(decoded, binary.LittleEndian, expected)
		require.NoError(t, err)
		decoded = decoded[4*n:]

		// Borrow GGML's actual bytes at an odd address with guard bytes.
		storage := bytes.Repeat([]byte{0x5a}, len(want)+2)
		copy(storage[1:], want)
		var v interface {
			Bytes() []byte
			At(int) float32
			Encode([]float32)
			Decode([]float32)
		}
		if w == 4 {
			v = NewQ4(n, storage[1:])
		} else {
			v = NewQ8(n, storage[1:])
		}
		require.Same(t, &storage[1], &v.Bytes()[0])
		require.Equal(t, want, v.Bytes())
		got := make([]float32, n)
		v.Decode(got)
		for i, value := range expected {
			checkGGMLValue(t, w, i, value, got[i])
			checkGGMLValue(t, w, i, value, v.At(i))
		}
		clear(v.Bytes())
		v.Encode(src)
		for i := range blocks {
			lo, hi := stride*i, stride*(i+1)
			assert.Equal(t, want[lo:hi], v.Bytes()[lo:hi], "Q%d block %d", w, i)
		}
		assert.Equal(t, byte(0x5a), storage[0])
		assert.Equal(t, byte(0x5a), storage[len(storage)-1])
		output = append(output, v.Bytes()...)
	}

	// The optional regeneration script passes both encoded rows back to C.
	if path := os.Getenv("FLOATS_GGML_OUTPUT"); path != "" {
		require.NoError(t, os.WriteFile(path, output, 0600))
	}
}

func checkGGMLValue(t *testing.T, w, i int, want, got float32) {
	// Overflowed scales times zero produce NaNs with CPU-specific bits.
	if math.Float32bits(want) != math.Float32bits(got) && !(want != want && got != got) {
		t.Fatalf("Q%d element %d: want %08x, got %08x", w, i, math.Float32bits(want), math.Float32bits(got))
	}
}

// Fix the Q8 scale at one, then compare both encoders with roundf on
// either side of every halfway case, including the predecessor of 0.5.
func TestQ8Rounding(t *testing.T) {
	var input [32]float32
	input[0] = 127
	var raw [34]byte
	x := NewQ8(32)
	for k := -127; k < 127; k++ {
		tie := float32(k) + .5
		input[1] = math.Nextafter32(tie, -128)
		input[2] = tie
		input[3] = math.Nextafter32(tie, 128)
		x.Encode(input[:])
		ggml.Encode(raw[:], input[:], 8)
		for i := 1; i <= 3; i++ {
			want := int8(math.Round(float64(input[i])))
			require.Equal(t, want, int8(raw[2+i]))
			require.Equal(t, want, int8(x.Bytes()[2+i]))
		}
	}
}

func TestQParity(t *testing.T) {
	r := rand.New(rand.NewPCG(61, 23))
	for _, w := range []int{4, 8} {
		for blocks := 1; blocks <= 97; blocks++ {
			n := blocks * 32
			src := make([]float32, n)
			for b := range blocks {
				// Exercise signed ties at arbitrary positions and
				// the full float32 exponent range.
				block := src[b*32:][:32]
				peak := math.Float32frombits(r.Uint32() % 0x7f800000)
				for i := range block {
					block[i] = (2*r.Float32() - 1) * peak
				}
				block[r.IntN(32)] = peak
				block[r.IntN(32)] = -peak
			}
			raw := make([]byte, 1+blocks*(2+4*w))[1:]
			want := make([]byte, len(raw))
			ggml.Encode(want, src, w)
			got, expected := make([]float32, n), make([]float32, n)
			if w == 4 {
				v := NewQ4(n, raw)
				v.Encode(src)
				v.Decode(got)
			} else {
				v := NewQ8(n, raw)
				v.Encode(src)
				v.Decode(got)
			}
			require.Equal(t, want, raw, "Q%d, %d blocks", w, blocks)
			ggml.Decode(expected, want, w)
			for i := range expected {
				checkGGMLValue(t, w, i, expected[i], got[i])
			}
		}
	}
}

func TestQStorage(t *testing.T) {
	// A valid byte count can overflow the element count on 32-bit targets.
	assert.False(t, qValidSize((math.MaxInt/32+1)*18, 18))
	a, b := NewQ4(64), NewQ8(64)
	large := NewQ4(4096).Clone()
	require.Equal(t, len(large.Bytes()), cap(large.Bytes()))
	require.Panics(t, func() { large.Slice(4096, 4128) })
	var decoded Q8
	require.NoError(t, decoded.UnmarshalBinary(make([]byte, SizeQ8(4096))))
	require.Equal(t, len(decoded.Bytes()), cap(decoded.Bytes()))
	require.Panics(t, func() { decoded.Slice(4096, 4128) })
	assert.Panics(t, func() { a.Slice(1, 32) })
	assert.Panics(t, func() { b.Slice(0, 33) })
	assert.Panics(t, func() { a.Slice(1, 1) })
	DotBatch(nil, []Q4{}, make([]float32, 32))
	DotBatch(nil, []Q8{}, make([]float32, 32))
	var v [32]float32
	v[0], v[1] = 8, -8
	a.Slice(32, 64).Encode(v[:])
	b.Slice(32, 64).Encode(v[:])
	assert.Zero(t, a.At(0))
	assert.Zero(t, b.At(0))
	assert.Equal(t, float32(8), a.At(32))
	assert.Equal(t, float32(-7), a.At(33))
	assert.Equal(t, uint16(0xbc00), binary.LittleEndian.Uint16(a.Bytes()[18:]))
	assert.Positive(t, b.At(32))
	before := b.Clone()
	b.Scale(-2)
	assert.Equal(t, -2*before.At(32), b.At(32))
	assert.Equal(t, before.Bytes()[36:], b.Bytes()[36:])
	b.Scale(0)
	assert.True(t, b.Equal(NewQ8(64)))
	assert.False(t, bytes.Equal(b.Bytes(), NewQ8(64).Bytes()))
	assert.Equal(t, uint16(0x8000), binary.LittleEndian.Uint16(b.Bytes()[34:]))
	a.Scale(math.MaxFloat32)
	assert.True(t, math.IsInf(float64(a.At(32)), 1))
	a.Scale(0)
	assert.True(t, math.IsNaN(float64(a.At(32))))
}

func TestQSpecial(t *testing.T) {
	for _, w := range []int{4, 8} {
		stride := 2 + 4*w
		b := qBlocks{make([]byte, 2*stride)}
		at := Q4(b).At
		if w == 8 {
			at = Q8(b).At
		}
		var v [64]float32
		v[0], v[33] = 1, float32(math.Inf(-1))
		b.encode(v[:], w)
		assert.Positive(t, at(0))
		require.Equal(t, uint16(0x7e00), binary.LittleEndian.Uint16(b.data[stride:]))
		assert.Equal(t, make([]byte, stride-2), b.data[stride+2:])
		assert.False(t, b.equal(b.data, w))
		v[33] = math.MaxFloat32
		b.encode(v[:], w)
		// An infinite scale with a zero code produces a NaN, even in
		// reductions where multiplying a final block sum would hide it.
		assert.True(t, math.IsInf(float64(at(33)), 1))
		assert.True(t, math.IsNaN(float64(at(32))))
		dot, _, _ := b.reduce(nil, v[:], w, ggml.Dot32)
		assert.True(t, math.IsNaN(dot))
		d, n, _ := b.reduce(nil, v[:], w, ggml.DotNorm)
		assert.True(t, math.IsNaN(d) && math.IsNaN(n))
		assert.True(t, math.IsNaN(b.norm(w)))
		v[33] = 0x1p-130
		b.encode(v[:], w)
		assert.Zero(t, at(33))
		clear(v[:])
		b.encode(v[:], w)
		v[1] = 3
		b.normalize(v[:], w)
		assert.Zero(t, v[1])
	}
}

func TestQArithmetic(t *testing.T) {
	r := rand.New(rand.NewPCG(72, 42))
	for _, w := range []int{4, 8} {
		stride := 2 + 4*w
		for blocks := 1; blocks <= 97; blocks++ {
			x, y := make([]byte, blocks*stride+1)[1:], make([]byte, blocks*stride+3)[3:]
			q := make([]float32, blocks*32+1)[1:]
			for i := range q {
				q[i] = float32(r.NormFloat64())
			}
			for _, b := range [][]byte{x, y} {
				for i := range b {
					b[i] = byte(r.Uint32())
				}
				for i := 0; i < len(b); i += stride {
					binary.LittleEndian.PutUint16(b[i:], New16(float32(r.NormFloat64())).Bits())
					b[i+2] = 128
				}
			}
			for op := ggml.Dot32; op <= ggml.Distance; op++ {
				a, b, c := qBlocks{x}.reduce(y, q, w, op)
				d, e, f := ggml.Reduce(x, y, q, w, op)
				assert.InDelta(t, d, a, 1e-12*max(1, math.Abs(d)))
				assert.InDelta(t, e, b, 1e-12*max(1, math.Abs(e)))
				assert.InDelta(t, f, c, 1e-12*max(1, math.Abs(f)))
			}
			if w == 4 {
				checkQBatch(t, Q4{x}, Q4{y}, q)
			} else {
				checkQBatch(t, Q8{x}, Q8{y}, q)
			}
		}
	}
}

func checkQBatch[V Vector](t *testing.T, x, y V, q []float32) {
	var rows [33]V
	var dst, want [33]float32
	for i := range rows {
		rows[i] = [2]V{x, y}[i%2]
		want[i] = Dot(rows[i], q)
	}
	for _, n := range []int{3, len(rows)} {
		DotBatch(dst[:n], rows[:n], q)
		assert.Equal(t, want[:n], dst[:n])
	}
}

func FuzzQ(f *testing.F) {
	f.Add(bytes.Repeat([]byte{0x80, 0xbc}, 26))
	f.Add([]byte{0, 0, 0, 0, 0, 0, 128, 63})
	f.Add([]byte{0xff, 0xff, 0x7f, 0x7f, 1, 0, 0, 0})
	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) < 4 {
			return
		}
		if len(data) >= 52 {
			x, y := NewQ4(32, data[:18]), NewQ8(32, data[18:52])
			var xy, xx, yy, distance float64
			for i := range 32 {
				a, b := float64(x.At(i)), float64(y.At(i))
				distance += (a - b) * (a - b)
				xy += a * b
				xx += a * a
				yy += b * b
			}
			got := x.Quadrance(y)
			if math.IsNaN(distance) || math.IsInf(distance, 1) {
				checkGGMLValue(t, 4, 0, float32(distance), got)
			} else {
				require.InDelta(t, distance, got, distance*2e-7)
			}
			// One block has a single pair of scales, so finite products
			// and their sum are exact in float64 regardless of lane order.
			d, n := y.DotNorm(x)
			checkGGMLValue(t, 4, 0, float32(xy), x.Dot(y))
			checkGGMLValue(t, 8, 0, float32(xy), d)
			checkGGMLValue(t, 8, 1, float32(yy), n)
			checkGGMLValue(t, 4, 1, similarity(xy, xx, yy), x.Cosine(y))
		}
		var v [96]float32
		for i := range v {
			v[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[4*(i%(len(data)/4)):]))
		}
		for _, w := range []int{4, 8} {
			x := qBlocks{make([]byte, 3*(2+w*4))}
			at := Q4(x).At
			if w == 8 {
				at = Q8(x).At
			}
			ref := make([]byte, len(x.data))
			ggml.Encode(ref, v[:], w)
			x.encode(v[:], w)
			require.Equal(t, ref, x.data)
			var dst [96]float32
			x.decode(dst[:], w)
			for i, d := range dst {
				checkGGMLValue(t, w, i, at(i), d)
			}
		}
	})
}

func TestQBatchStorage(t *testing.T) {
	const n = 4096
	q := make([]float32, n)
	for i := range q {
		q[i] = float32(i%23) - 11
	}
	a, b := NewQ4(n), NewQ8(n)
	a.Encode(q)
	b.Encode(q)
	var x [32]Q4
	var y [32]Q8
	for i := range x {
		x[i], y[i] = a, b
	}
	var out [32]float32
	require.Zero(t, testing.AllocsPerRun(10, func() {
		DotBatch(out[:], x[:], q)
		DotBatch(out[:], y[:], q)
	}))
	// The prepared path must still fall back on nonfinite input.
	q[n-1] = float32(math.NaN())
	DotBatch(out[:], x[:], q)
	assert.True(t, math.IsNaN(float64(out[31])))
	DotBatch(out[:], y[:], q)
	assert.True(t, math.IsNaN(float64(out[31])))
}

// A reciprocal that overflows forces zero codes (8 for Q4). The next
// representable scale still has a finite reciprocal, even though both
// scales round to zero in binary16.
func TestQReciprocalBoundary(t *testing.T) {
	for _, w := range []int{4, 8} {
		divisor, zero, full := float32(8), byte(8), byte(0)
		if w == 8 {
			divisor, zero, full = 127, 0, 127
		}
		var src [96]float32
		for j := range 3 {
			d := math.Float32frombits(math.Float32bits(0x1p-128) + uint32(j) - 1)
			src[j*32] = d * divisor
		}
		stride := 2 + w*4
		b := qBlocks{make([]byte, 3*stride)}
		b.encode(src[:], w)
		for j, want := range []byte{zero, zero, full} {
			code := b.data[j*stride+2]
			if w == 4 {
				code &= 15
			}
			assert.Equal(t, want, code, "Q%d block %d", w, j)
		}
	}
}

func TestQHalfConversion(t *testing.T) {
	const n = 65536
	src := NewFP16(n, make([]byte, 2*n+1)[1:])
	for i := range src {
		src[i] = FromBits16(uint16(i))
	}
	checkQHalf(t, src, NewQ4, SizeQ4)
	checkQHalf(t, src, NewQ8, SizeQ8)
}

func checkQHalf[V Vector](t *testing.T, src FP16, newQ func(int, ...[]byte) V, size func(int) int) {
	n := src.Len()
	tmp := make([]float32, n)
	x := newQ(n, make([]byte, size(n)+1)[1:])
	ref := newQ(n)
	src.Decode(tmp)
	stride := size(n) / (n / 32)
	ggml.Encode(ref.Bytes(), tmp, (stride-2)/4)
	Convert(x, src)
	require.Equal(t, ref.Bytes(), x.Bytes())
	got, want := NewFP16(n), NewFP16(n)
	// Include every binary16 scale and arbitrary payloads, including -128.
	raw := x.Bytes()

	for i := range raw {
		raw[i] = byte(i * 71)
	}
	for k := range 32 {
		for j := range n / 32 {
			binary.LittleEndian.PutUint16(raw[j*stride:], uint16(k*n/32+j))
		}
		x.Decode(tmp)
		want.Encode(tmp)
		Convert(got, x)
		if !bytes.Equal(got.Bytes(), want.Bytes()) {
			for i, v := range got {
				if v != want[i] {
					t.Fatalf("%T at %d scale group %d: got %04x want %04x", x, i, k, v.Bits(), want[i].Bits())
				}
			}
		}
	}
	require.Zero(t, testing.AllocsPerRun(10, func() { Convert(got, x); Convert(x, src) }))
}

func TestQBatchValidation(t *testing.T) {
	checkQBatchValidation(t, NewQ4)
	checkQBatchValidation(t, NewQ8)
}

func checkQBatchValidation[V Vector](t *testing.T, newVector func(int, ...[]byte) V) {
	rows := make([]V, 33)
	dst := make([]float32, len(rows))
	for i := range rows {
		rows[i] = newVector(32)
		dst[i] = float32(i + 1)
	}
	before := append([]float32(nil), dst...)
	for _, n := range []int{0, 31, 33, 64} {
		assert.Panics(t, func() { DotBatch(dst, rows, make([]float32, n)) })
		require.Equal(t, before, dst)
	}
	rows[len(rows)-1] = newVector(64)
	assert.Panics(t, func() { DotBatch(dst, rows, make([]float32, 32)) })
	assert.Panics(t, func() { CosineBatch(dst, rows, make([]float32, 32)) })
	require.Equal(t, before, dst)
}

func TestQCross(t *testing.T) {
	r := rand.New(rand.NewPCG(17, 89))
	for _, blocks := range []int{0, 1, 2, 3, 11, 48, 97} {
		n := blocks * QBlockSize
		x := NewQ4(n, make([]byte, SizeQ4(n)+1)[1:])
		y := NewQ8(n, make([]byte, SizeQ8(n)+3)[3:])
		for i := range blocks {
			a, b := x.Bytes()[i*18:][:18], y.Bytes()[i*34:][:34]
			binary.LittleEndian.PutUint16(a, New16(float32(r.NormFloat64())).Bits())
			binary.LittleEndian.PutUint16(b, New16(float32(r.NormFloat64())).Bits())
			for j := range a[2:] {
				a[2+j] = byte(r.Uint32())
			}
			for j := range b[2:] {
				b[2+j] = byte(r.Uint32())
			}
			a[2+i%16] = 0
			b[2+i%32] = 128
		}
		var xx, xy, yy float64
		for i := range n {
			a, b := float64(x.At(i)), float64(y.At(i))
			xx += a * a
			xy += a * b
			yy += b * b
		}
		dx, nx := x.DotNorm(y)
		dy, ny := y.DotNorm(x)
		for _, v := range []float32{dx, dy, x.Dot(y), y.Dot(x)} {
			require.Equal(t, float32(xy), v)
		}
		require.Equal(t, float32(xx), nx)
		require.Equal(t, float32(yy), ny)
		if n > 0 {
			require.InDelta(t, xy/math.Sqrt(xx*yy), x.Cosine(y), 1e-6)
			require.Equal(t, x.Cosine(y), y.Cosine(x))
		}
	}
	x, y := NewQ4(32), NewQ8(32)
	require.Panics(t, func() { x.Dot(NewQ8(64)) })
	require.Panics(t, func() { y.Cosine(NewQ4(0)) })
	require.True(t, math.IsNaN(float64(y.Cosine(x))))
	binary.LittleEndian.PutUint16(x.Bytes(), 0x7c00)
	x.Bytes()[2] = 0x88
	d, n := x.DotNorm(y)
	require.True(t, math.IsNaN(float64(d)) && math.IsNaN(float64(n)))
	d, n = y.DotNorm(x)
	require.True(t, math.IsNaN(float64(d)))
	require.Zero(t, n)
	require.True(t, math.IsNaN(float64(y.Dot(x))))
}

func TestMixedPairs(t *testing.T) {
	for n := 1; n <= 97; n++ {
		a := NewFP4(n, make([]byte, SizeFP4(n)+1)[1:])
		b := NewFP8(n, make([]byte, n+1)[1:])
		for i := range a.Bytes() {
			a.Bytes()[i] = byte(13*i + 3)
		}
		for i := range b.Bytes() {
			b.Bytes()[i] = byte(17 * i % 127)
		}
		var dot, norm, other float64
		for i := range n {
			v := float64(a.At(i))
			u := float64(b.At(i))
			dot += v * u
			other += u * u
			norm += v * v
		}
		d, xx := a.DotNorm(b)
		require.Equal(t, float32(dot), d)
		require.Equal(t, float32(norm), xx)
		require.Equal(t, d, a.Dot(b))
		if norm*other > 0 {
			require.InDelta(t, dot/math.Sqrt(norm*other), a.Cosine(b), 1e-6)
		}
		b.Bytes()[0] = 255
		d, xx = a.DotNorm(b)
		require.True(t, math.IsNaN(float64(d)))
		require.Equal(t, float32(norm), xx)
		_, yy := b.DotNorm(a)
		require.True(t, math.IsNaN(float64(yy)))
	}
}
