package floats

import (
	"bytes"
	"encoding"
	"encoding/binary"
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestBinary(t *testing.T) {
	t.Run("empty", func(t *testing.T) {
		checkBinary(t, FP4{}, make([]byte, 8))
		checkBinary(t, FP8{}, nil)
		checkBinary(t, FP16{}, nil)
		checkBinary(t, MXFP4{}, nil)
		checkBinary(t, MXFP8{}, nil)
	})
	t.Run("FP4", func(t *testing.T) {
		for _, n := range []int{3, 4} {
			x := NewFP4(n, []byte{0x82, 0xf7})
			checkBinary(t, x, []byte{byte(n), 0, 0, 0, 0, 0, 0, 0, 0x82, 0xf7})
		}
	})
	t.Run("FP8", func(t *testing.T) {
		checkBinary(t, FP8{0x7f, 0xff, 0, 0x80}, []byte{0x7f, 0xff, 0, 0x80})
	})
	t.Run("FP16", func(t *testing.T) {
		checkBinary(t, FP16{0x8000, 0x7c01, 0xfe34, 0x3c00}, []byte{0, 0x80, 1, 0x7c, 0x34, 0xfe, 0, 0x3c})
	})
	t.Run("MX", func(t *testing.T) {
		// Distinct scales and blocks catch accidental interleaving.
		data := make([]byte, 64)
		for i := range data {
			data[i] = byte(i)
		}
		scales := []E8M0{0, 255}
		checkBinary(t, MXFP4{Data: data[:32], Scales: scales}, append(bytes.Clone(data[:32]), 0, 255))
		checkBinary(t, MXFP8{Data: data, Scales: scales}, append(bytes.Clone(data), 0, 255))
		for _, v := range []encoding.BinaryUnmarshaler{&MXFP4{}, &MXFP8{}} {
			buf := make([]byte, 17*33)
			assert.Equal(t, 1.0, testing.AllocsPerRun(100, func() {
				_ = v.UnmarshalBinary(buf)
			}))
		}
	})
}

type binaryVector[V any] interface {
	encoding.BinaryMarshaler
	encoding.BinaryAppender
	EqualBits(V) bool
}

func checkBinary[V binaryVector[V], P interface {
	*V
	encoding.BinaryUnmarshaler
}](t *testing.T, x V, want []byte) {
	t.Helper()
	buf, err := x.MarshalBinary()
	require.NoError(t, err)
	require.Equal(t, want, buf)

	var out V
	require.NoError(t, P(&out).UnmarshalBinary(buf))
	clear(buf)
	assert.True(t, out.EqualBits(x))

	// Both the decoded vector and the original must outlive the encoding.
	after, err := out.MarshalBinary()
	require.NoError(t, err)
	assert.Equal(t, want, after)
	dst := make([]byte, 1, len(want)+1)
	dst[0] = 42
	got, err := x.AppendBinary(dst)
	require.NoError(t, err)
	assert.Equal(t, append([]byte{42}, want...), got)
	assert.Zero(t, testing.AllocsPerRun(100, func() {
		got, err = x.AppendBinary(dst)
	}))
	assert.NoError(t, err)
	assert.Equal(t, append([]byte{42}, want...), got)
}

func TestBinaryErrors(t *testing.T) {
	t.Run("FP4", func(t *testing.T) {
		x := NewFP4(2, []byte{0x72})
		for _, bad := range [][]byte{
			nil,
			make([]byte, 7),
			binary.LittleEndian.AppendUint64(nil, math.MaxUint64),
			binary.LittleEndian.AppendUint64(nil, 2),
			make([]byte, 9),
		} {
			assert.Error(t, x.UnmarshalBinary(bad))
			assert.Equal(t, 2, x.Len())
			assert.Equal(t, []byte{0x72}, x.Bytes())
		}
	})
	t.Run("FP16", func(t *testing.T) {
		x := FP16{0x1234}
		assert.Error(t, x.UnmarshalBinary([]byte{0, 1, 2}))
		assert.Equal(t, FP16{0x1234}, x)
	})
	t.Run("MX", func(t *testing.T) {
		x, y := NewMXFP4(32), NewMXFP8(32)
		assert.Error(t, x.UnmarshalBinary(make([]byte, 16)))
		assert.Error(t, y.UnmarshalBinary(make([]byte, 34)))
		assert.Equal(t, NewMXFP4(32), x)
		assert.Equal(t, NewMXFP8(32), y)

		// Validate the 32-bit length limit without a gigabyte allocation.
		_, ok := mxBinaryLen(17*(math.MaxInt/MXBlockSize+1), 4)
		assert.False(t, ok)

		x.Data = x.Data[:15]
		y.Scales = nil
		for _, bad := range []encoding.BinaryAppender{x, y} {
			dst := []byte{1, 2, 3}
			got, err := bad.AppendBinary(dst[:1])
			assert.Error(t, err)
			assert.Equal(t, []byte{1}, got)
			assert.Equal(t, []byte{1, 2, 3}, dst)
		}
	})
}

func FuzzBinary(f *testing.F) {
	f.Add([]byte{})
	f.Add([]byte{1, 0, 0, 0, 0, 0, 0, 0, 0xf0})
	f.Add(bytes.Repeat([]byte{0x7f}, 17))
	f.Add(bytes.Repeat([]byte{0xff}, 66))
	f.Fuzz(func(t *testing.T, src []byte) {
		var a FP4
		var b FP8
		var c FP16
		var d MXFP4
		var e MXFP8
		for _, v := range []interface {
			encoding.BinaryUnmarshaler
			encoding.BinaryMarshaler
		}{&a, &b, &c, &d, &e} {
			if v.UnmarshalBinary(src) != nil {
				continue
			}
			got, err := v.MarshalBinary()
			require.NoError(t, err)
			assert.True(t, bytes.Equal(src, got))
			switch v := v.(type) {
			case *FP16:
				if binary.NativeEndian.Uint16([]byte{1, 0}) == 1 {
					assert.True(t, v.EqualBits(NewFP16(v.Len(), got)))
				}
			case *MXFP4:
				assert.True(t, v.EqualBits(NewMXFP4(v.Len(), src)))
			case *MXFP8:
				assert.True(t, v.EqualBits(NewMXFP8(v.Len(), src)))
			}
		}
	})
}
