package floats

import (
	"bytes"
	"encoding/binary"
	"math"
	"math/rand/v2"
	"os"
	"testing"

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

func TestQParity(t *testing.T) {
	r := rand.New(rand.NewPCG(61, 23))
	for _, w := range []int{4, 8} {
		for blocks := 1; blocks <= 65; blocks++ {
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
			qEncode(want, src, w)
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
			qDecode(expected, want, w)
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
	assert.False(t, b.EqualBits(NewQ8(64)))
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
		var v [64]float32
		v[0], v[33] = 1, float32(math.Inf(-1))
		b.encode(v[:], w)
		assert.Positive(t, b.at(0, w))
		require.Equal(t, uint16(0x7e00), binary.LittleEndian.Uint16(b.data[stride:]))
		assert.Equal(t, make([]byte, stride-2), b.data[stride+2:])
		assert.False(t, b.equal(b.data, w))
		v[33] = math.MaxFloat32
		b.encode(v[:], w)
		// An infinite scale with a zero code produces a NaN, even in
		// reductions where multiplying a final block sum would hide it.
		assert.True(t, math.IsInf(float64(b.at(33, w)), 1))
		assert.True(t, math.IsNaN(float64(b.at(32, w))))
		d, n, _ := b.reduce(nil, v[:], w, qDotNorm32)
		assert.True(t, math.IsNaN(d) && math.IsNaN(n))
		assert.True(t, math.IsNaN(b.norm(w)))
		v[33] = 0x1p-130
		b.encode(v[:], w)
		assert.Zero(t, b.at(33, w))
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
		for blocks := 1; blocks <= 65; blocks++ {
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
			for op := qDot32; op <= qDistance; op++ {
				a, b, c := qBlocks{x}.reduce(y, q, w, op)
				d, e, f := qReduce(x, y, q, w, op)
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
	rows := []V{x, y, x}
	var dst [3]float32
	DotBatch(dst[:], rows, q)
	assert.Equal(t, [3]float32{x.Dot32(q), y.Dot32(q), x.Dot32(q)}, dst)
}

func FuzzQ(f *testing.F) {
	f.Add([]byte{0, 0, 0, 0, 0, 0, 128, 63})
	f.Add([]byte{0xff, 0xff, 0x7f, 0x7f, 1, 0, 0, 0})
	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) < 4 {
			return
		}
		var v [96]float32
		for i := range v {
			v[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[4*(i%(len(data)/4)):]))
		}
		for _, w := range []int{4, 8} {
			x := qBlocks{make([]byte, 3*(2+w*4))}
			ref := make([]byte, len(x.data))
			qEncode(ref, v[:], w)
			x.encode(v[:], w)
			require.Equal(t, ref, x.data)
			var dst [96]float32
			x.decode(dst[:], w)
			for i, d := range dst {
				checkGGMLValue(t, w, i, x.at(i, w), d)
			}
		}
	})
}
