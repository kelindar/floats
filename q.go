// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

package floats

import (
	"bytes"
	"errors"
	"iter"
	"math"

	"github.com/kelindar/floats/internal/ggml"
)

// QBlockSize is the number of elements sharing one GGML binary16 scale.
const QBlockSize = 32

type qBlocks struct{ data []byte }

// Q4 is a mutable view of GGML Q4_0 blocks. Each block contains a signed
// little-endian binary16 scale and 16 bytes pairing positions i and i+16.
type Q4 qBlocks

// Q8 is a mutable view of GGML Q8_0 blocks. Each block contains a
// little-endian binary16 scale followed by 32 signed bytes.
type Q8 qBlocks

// Constant divisors let the compiler count complete blocks without DIV.
func (x qBlocks) blocks(w int) int {
	if w == 4 {
		return len(x.data) / 18
	}
	return len(x.data) / 34
}

func qSize(n, stride int) int {
	if n < 0 || n%QBlockSize != 0 || n/QBlockSize > math.MaxInt/stride {
		panic("floats: invalid block vector length")
	}
	return n / QBlockSize * stride
}

func qValidSize(size, stride int) bool {
	return size%stride == 0 && size/stride <= math.MaxInt/QBlockSize
}

// Limit capacity as well as length so a later Slice cannot reach
// allocator padding beyond the last complete block.
func cloneBlocks(data []byte) []byte {
	return bytes.Clone(data)[:len(data):len(data)]
}

func (x *qBlocks) unmarshal(src []byte, stride int) error {
	if !qValidSize(len(src), stride) {
		return errors.New("floats: invalid quantized payload length")
	}
	x.data = cloneBlocks(src)
	return nil
}

func (x qBlocks) block(i, stride int) []byte {
	if uint(i) >= uint(len(x.data)/stride*32) {
		panic("floats: index out of range")
	}
	return x.data[i/32*stride:]
}

func (x qBlocks) encode(src []float32, w int) {
	if len(src) != x.blocks(w)*QBlockSize {
		panic("floats: unequal lengths")
	}
	x.encodeBlocks(src, w)
}

// encodeBlocks receives complete blocks already checked by SizeQ4,
// SizeQ8 or the receiver length check above.
func (x qBlocks) encodeBlocks(src []float32, w int) {
	if len(src) > 0 && !qEncodeVector(x.data, src, w) {
		ggml.Encode(x.data, src, w)
	}
}

func (x qBlocks) decode(dst []float32, w int) {
	n := x.blocks(w) * QBlockSize
	if len(dst) < n {
		panic("floats: short destination")
	}
	if n > 0 && !qDecodeVector(dst[:n], x.data, w) {
		ggml.Decode(dst[:n], x.data, w)
	}
}

// SizeQ4 returns the storage for n elements. Invalid lengths panic.
func SizeQ4(n int) int { return qSize(n, 18) }

// NewQ4 accepts a length or float32 values. A length allocates a zero
// vector or borrows the supplied buffer unchanged. Values are encoded
// into new storage or the first SizeQ4(len(values)) bytes of the buffer.
// Invalid lengths, short buffers and multiple buffers panic.
// The length must be a multiple of QBlockSize.
func NewQ4[T int | []float32](src T, buf ...[]byte) Q4 {
	n, values := vectorInput(src)
	x := Q4{storage(SizeQ4(n), buf)}
	if values != nil {
		qBlocks(x).encodeBlocks(values, 4)
	}
	return x
}

// Len returns the number of elements.
func (x Q4) Len() int { return qBlocks(x).blocks(4) * QBlockSize }

// Bytes borrows the complete GGML blocks, including scales. Writes change x.
func (x Q4) Bytes() []byte { return x.data }

// Clone copies x into independent storage.
func (x Q4) Clone() Q4 { return Q4{cloneBlocks(x.data)} }

// Slice borrows x[start:end]. Both bounds must be block aligned.
func (x Q4) Slice(start, end int) Q4 {
	lo, hi := SizeQ4(start), SizeQ4(end)
	return Q4{x.data[lo:hi:hi]}
}

// At returns the decoded element at i.
func (x Q4) At(i int) float32 {
	b := qBlocks(x).block(i, 18)
	return ggml.ReadScale(b) * float32(ggml.Code4(b, i))
}

// All yields indexes and decoded values in order.
func (x Q4) All() iter.Seq2[int, float32] { return ggml.All(x.data, 4) }

// Encode quantizes exactly Len values. A nonfinite value marks its block NaN.
func (x Q4) Encode(src []float32) { qBlocks(x).encode(src, 4) }

// Decode writes Len values into dst. A short destination panics before writing.
func (x Q4) Decode(dst []float32) { qBlocks(x).decode(dst, 4) }

// Equal compares decoded values. Signed zeros compare equal and NaNs unequal.
func (x Q4) Equal(y Q4) bool { return qBlocks(x).equal(y.data, 4) }

// MarshalBinary copies the raw GGML blocks without framing.
func (x Q4) MarshalBinary() ([]byte, error) { return x.AppendBinary(nil) }

// AppendBinary appends the raw GGML blocks to dst.
func (x Q4) AppendBinary(dst []byte) ([]byte, error) { return append(dst, x.data...), nil }

// UnmarshalBinary replaces x with a copy. Invalid lengths leave x unchanged.
func (x *Q4) UnmarshalBinary(src []byte) error { return (*qBlocks)(x).unmarshal(src, 18) }

func (x Q4) dot32(y []float32) float32 {
	d, _, _ := qBlocks(x).reduce(nil, y, 4, ggml.Dot32)
	return float32(d)
}

func (x Q4) dotNorm32(y []float32) (dot, norm2 float32) {
	d, n, _ := qBlocks(x).reduce(nil, y, 4, ggml.DotNorm)
	return float32(d), float32(n)
}

func (x Q4) cosine32(y []float32) float32 {
	return similarity(qBlocks(x).reduce(nil, y, 4, ggml.Cosine32))
}

// DistanceSquared returns the squared Euclidean distance.
func (x Q4) DistanceSquared(y Q4) float32 {
	d, _, _ := qBlocks(x).reduce(y.data, nil, 4, ggml.Distance)
	return float32(d)
}

// Norm returns the Euclidean length.
func (x Q4) Norm() float32 { return float32(qBlocks(x).norm(4)) }

// Normalize writes a unit vector into dst, or zeros for a zero norm.
func (x Q4) Normalize(dst []float32) { qBlocks(x).normalize(dst, 4) }

// Sum returns the sum of decoded values.
func (x Q4) Sum() float32 { return qBlocks(x).sum(4) }

// MinMax returns both extrema. Empty input panics.
func (x Q4) MinMax() (float32, float32) { return qBlocks(x).minMax(4) }

// Axpy adds alpha*x to an equal-length, disjoint destination.
func (x Q4) Axpy(dst []float32, alpha float32) { qBlocks(x).axpy(dst, alpha, 4) }

// Scale multiplies each block scale by factor, rounding to binary16.
func (x Q4) Scale(factor float32) { qBlocks(x).scale(factor, 4) }

// SizeQ8 returns the storage for n elements. Invalid lengths panic.
func SizeQ8(n int) int { return qSize(n, 34) }

// NewQ8 accepts a length or float32 values. A length allocates a zero
// vector or borrows the supplied buffer unchanged. Values are encoded
// into new storage or the first SizeQ8(len(values)) bytes of the buffer.
// Invalid lengths, short buffers and multiple buffers panic.
// The length must be a multiple of QBlockSize.
func NewQ8[T int | []float32](src T, buf ...[]byte) Q8 {
	n, values := vectorInput(src)
	x := Q8{storage(SizeQ8(n), buf)}
	if values != nil {
		qBlocks(x).encodeBlocks(values, 8)
	}
	return x
}

// Len returns the number of elements.
func (x Q8) Len() int { return qBlocks(x).blocks(8) * QBlockSize }

// Bytes borrows the complete GGML blocks, including scales. Writes change x.
func (x Q8) Bytes() []byte { return x.data }

// Clone copies x into independent storage.
func (x Q8) Clone() Q8 { return Q8{cloneBlocks(x.data)} }

// Slice borrows x[start:end]. Both bounds must be block aligned.
func (x Q8) Slice(start, end int) Q8 {
	lo, hi := SizeQ8(start), SizeQ8(end)
	return Q8{x.data[lo:hi:hi]}
}

// At returns the decoded element at i.
func (x Q8) At(i int) float32 {
	b := qBlocks(x).block(i, 34)
	return ggml.ReadScale(b) * float32(int8(b[2+i%32]))
}

// All yields indexes and decoded values in order.
func (x Q8) All() iter.Seq2[int, float32] { return ggml.All(x.data, 8) }

// Encode quantizes exactly Len values. A nonfinite value marks its block NaN.
func (x Q8) Encode(src []float32) { qBlocks(x).encode(src, 8) }

// Decode writes Len values into dst. A short destination panics before writing.
func (x Q8) Decode(dst []float32) { qBlocks(x).decode(dst, 8) }

// Equal compares decoded values. Signed zeros compare equal and NaNs unequal.
func (x Q8) Equal(y Q8) bool { return qBlocks(x).equal(y.data, 8) }

// MarshalBinary copies the raw GGML blocks without framing.
func (x Q8) MarshalBinary() ([]byte, error) { return x.AppendBinary(nil) }

// AppendBinary appends the raw GGML blocks to dst.
func (x Q8) AppendBinary(dst []byte) ([]byte, error) { return append(dst, x.data...), nil }

// UnmarshalBinary replaces x with a copy. Invalid lengths leave x unchanged.
func (x *Q8) UnmarshalBinary(src []byte) error { return (*qBlocks)(x).unmarshal(src, 34) }

func (x Q8) dot32(y []float32) float32 {
	d, _, _ := qBlocks(x).reduce(nil, y, 8, ggml.Dot32)
	return float32(d)
}

func (x Q8) dotNorm32(y []float32) (dot, norm2 float32) {
	d, n, _ := qBlocks(x).reduce(nil, y, 8, ggml.DotNorm)
	return float32(d), float32(n)
}

func (x Q8) cosine32(y []float32) float32 {
	return similarity(qBlocks(x).reduce(nil, y, 8, ggml.Cosine32))
}

// DistanceSquared returns the squared Euclidean distance.
func (x Q8) DistanceSquared(y Q8) float32 {
	d, _, _ := qBlocks(x).reduce(y.data, nil, 8, ggml.Distance)
	return float32(d)
}

// Norm returns the Euclidean length.
func (x Q8) Norm() float32 { return float32(qBlocks(x).norm(8)) }

// Normalize writes a unit vector into dst, or zeros for a zero norm.
func (x Q8) Normalize(dst []float32) { qBlocks(x).normalize(dst, 8) }

// Sum returns the sum of decoded values.
func (x Q8) Sum() float32 { return qBlocks(x).sum(8) }

// MinMax returns both extrema. Empty input panics.
func (x Q8) MinMax() (float32, float32) { return qBlocks(x).minMax(8) }

// Axpy adds alpha*x to an equal-length, disjoint destination.
func (x Q8) Axpy(dst []float32, alpha float32) { qBlocks(x).axpy(dst, alpha, 8) }

// Scale multiplies each block scale by factor, rounding to binary16.
func (x Q8) Scale(factor float32) { qBlocks(x).scale(factor, 8) }
