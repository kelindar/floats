// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

package floats

import (
	"iter"
	"math"
	"unsafe"

	"github.com/kelindar/floats/internal/ocp"
)

// FP4 is a borrowed view of two E2M1 elements per byte, low nibble first.
type FP4 struct {
	data []byte
	n    int
}

func nibble(data []byte, i int) float32 {
	return Float4(data[i/2] >> uint(i%2*4)).Float32()
}

func (x FP4) dot(y FP4) float32 {
	if x.n != y.n {
		panic("floats: unequal lengths")
	}
	n, sum := packedDotVector(x.data, y.data, x.n)
	for ; n+1 < x.n; n += 2 {
		a, b := x.data[n/2], y.data[n/2]
		sum += float64(ocp.Decode4(a)*ocp.Decode4(b) + ocp.Decode4(a>>4)*ocp.Decode4(b>>4))
	}
	if n < x.n {
		sum += float64(nibble(x.data, n) * nibble(y.data, n))
	}
	return float32(sum)
}

func (x FP4) dot32(y []float32) float32 {
	if x.n != len(y) {
		panic("floats: unequal lengths")
	}
	n, sum := packedDot32Vector(x.data, y)
	for ; n+1 < x.n; n += 2 {
		v := x.data[n/2]
		sum += ocp.Decode4(v) * y[n]
		sum += ocp.Decode4(v>>4) * y[n+1]
	}
	if n < x.n {
		sum += nibble(x.data, n) * y[n]
	}
	// A product or lane sum may overflow before an opposite term cancels
	// it. Retry only nonfinite reductions, widening both operands first.
	if math.Float32bits(sum)&0x7fffffff >= 0x7f800000 {
		return x.dot32Retry(y)
	}
	return sum
}

// Neumaier summation retains small residuals even if they precede two
// canceling products larger than MaxFloat32. Every product fits exactly
// in float64 when the query is finite.
func (x FP4) dot32Retry(y []float32) float32 {
	var sum, correction float64
	for i, v := range y {
		p := float64(nibble(x.data, i)) * float64(v)
		next := sum + p
		if math.Abs(sum) >= math.Abs(p) {
			correction += (sum - next) + p
		} else {
			correction += (p - next) + sum
		}
		sum = next
	}
	// An infinite query can make the correction NaN through Inf - Inf.
	if math.IsInf(sum, 0) {
		return float32(sum)
	}
	return float32(sum + correction)
}

// SizeFP4 returns the bytes needed for n elements. Invalid lengths panic.
// The byte count excludes the serialized element count.
func SizeFP4(n int) int {
	if n < 0 {
		panic("floats: invalid FP4 length")
	}
	return n/2 + n%2
}

// NewFP4 accepts a length or float32 values. A length allocates a zero
// vector or borrows the supplied buffer unchanged. Values are encoded
// into new storage or the first SizeFP4(len(values)) bytes of the buffer.
// Invalid lengths, short buffers and multiple buffers panic.
func NewFP4[T int | []float32](src T, buf ...[]byte) FP4 {
	n, values := vectorInput(src)
	x := FP4{storage(SizeFP4(n), buf), n}
	if values != nil {
		x.Encode(values)
	}
	return x
}

// Len returns the number of elements, excluding any padding.
func (x FP4) Len() int { return x.n }

// Bytes returns the underlying storage. Changes are visible through x.
func (x FP4) Bytes() []byte { return x.data }

// At returns the value at i.
func (x FP4) At(i int) float32 {
	if uint(i) >= uint(x.n) {
		panic("floats: index out of range")
	}
	return nibble(x.data, i)
}

// Set replaces the value at i without changing the adjacent nibble.
func (x FP4) Set(i int, v float32) {
	if uint(i) >= uint(x.n) {
		panic("floats: index out of range")
	}
	shift := uint(i % 2 * 4)
	x.data[i/2] = x.data[i/2]&^(15<<shift) | New4(v).Bits()<<shift
}

// Encode rounds exactly Len values into x and clears the unused high nibble.
func (x FP4) Encode(src []float32) {
	if len(src) != x.n {
		panic("floats: unequal lengths")
	}
	n := packedEncodeVector(x.data, src)
	for i := n; i+1 < x.n; i += 2 {
		x.data[i/2] = New4(src[i]).Bits() | New4(src[i+1]).Bits()<<4
	}
	if x.n%2 != 0 {
		x.data[x.n/2] = New4(src[x.n-1]).Bits()
	}
}

// Decode writes Len values into dst. A short destination panics before writing.
func (x FP4) Decode(dst []float32) {
	if len(dst) < x.n {
		panic("floats: short destination")
	}
	n := packedDecodeVector(dst[:x.n], x.data)
	for i := n; i < x.n; i++ {
		dst[i] = nibble(x.data, i)
	}
}

// FP8 is a vector of E4M3FN bytes. Slicing shares the backing storage.
type FP8 []Float8

// SizeFP8 returns the bytes needed for n elements. Invalid lengths panic.
func SizeFP8(n int) int {
	if n < 0 {
		panic("floats: invalid FP8 length")
	}
	return n
}

// NewFP8 accepts a length or float32 values. A length allocates a zero
// vector or borrows the supplied buffer unchanged. Values are encoded
// into new storage or the first SizeFP8(len(values)) bytes of the buffer.
// Invalid lengths, short buffers and multiple buffers panic.
func NewFP8[T int | []float32](src T, buf ...[]byte) FP8 {
	n, values := vectorInput(src)
	data := storage(SizeFP8(n), buf)
	x := FP8(unsafe.Slice((*Float8)(unsafe.Pointer(unsafe.SliceData(data))), n))
	if values != nil {
		x.Encode(values)
	}
	return x
}

// Len returns the number of elements.
func (x FP8) Len() int { return len(x) }

// At returns the value at i.
func (x FP8) At(i int) float32 { return x[i].Float32() }

// Set rounds v and stores it at i.
func (x FP8) Set(i int, v float32) { x[i] = New8(v) }

// Encode rounds exactly Len values into x.
func (x FP8) Encode(src []float32) { encode(x, src) }

// Decode writes Len values into dst. A short destination panics before writing.
func (x FP8) Decode(dst []float32) { decode(dst, x) }

func (x FP8) dot(y FP8) float32 { return dot(x, y) }

func (x FP8) dot32(y []float32) float32 { return dot32(x, y) }

// Sum returns the sum of the elements.
func (x FP8) Sum() float32 { return sum(x) }

// Norm returns the Euclidean length.
func (x FP8) Norm() float32 { return norm(x) }

func (x FP8) cosine(y FP8) float32 { return cosine(x, y) }

// Quadrance returns the squared Euclidean (L2) distance to a vector or []float32.
func (x FP8) Quadrance[Y operand](y Y) float32 { return Quadrance(x, y) }

func (x FP8) distance(y FP8) float32 { return distanceSquared(x, y) }

// MinMax returns both extrema. Empty input panics.
func (x FP8) MinMax() (float32, float32) { return minMax(x) }

// Scale multiplies all values by factor in place.
func (x FP8) Scale(factor float32) { scale(x, factor) }

// Normalize writes a unit vector into dst, or zeros for a zero vector.
func (x FP8) Normalize(dst []float32) { normalize(dst, x) }

// FP16 is a vector of native binary16 words. Slicing shares the backing storage.
type FP16 []Float16

// SizeFP16 returns the bytes needed for n elements. Invalid lengths panic.
// The size must fit in an int.
func SizeFP16(n int) int {
	if n < 0 || n > math.MaxInt/2 {
		panic("floats: invalid FP16 length")
	}
	return 2 * n
}

// NewFP16 accepts a length or float32 values. A length allocates a zero
// vector or borrows the supplied buffer unchanged. Values are encoded
// into new storage or the first SizeFP16(len(values)) bytes of the buffer.
// Invalid lengths, short buffers and multiple buffers panic.
// Words use native byte order. Any byte offset works on amd64 and arm64.
// Elsewhere, supply two-byte aligned storage.
func NewFP16[T int | []float32](src T, buf ...[]byte) FP16 {
	n, values := vectorInput(src)
	data := storage(SizeFP16(n), buf)
	// An empty byte view need not point at a complete half word.
	if n == 0 {
		if data == nil {
			return nil
		}
		return FP16{}
	}
	x := FP16(unsafe.Slice((*Float16)(unsafe.Pointer(unsafe.SliceData(data))), n))
	if values != nil {
		x.Encode(values)
	}
	return x
}

// Len returns the number of elements.
func (x FP16) Len() int { return len(x) }

// At returns the value at i.
func (x FP16) At(i int) float32 { return x[i].Float32() }

// Set rounds v and stores it at i.
func (x FP16) Set(i int, v float32) { x[i] = New16(v) }

// Encode rounds exactly Len values into x.
func (x FP16) Encode(src []float32) { encode(x, src) }

// Decode writes Len values into dst. A short destination panics before writing.
func (x FP16) Decode(dst []float32) { decode(dst, x) }

func (x FP16) dot(y FP16) float32 { return dot(x, y) }

func (x FP16) dot32(y []float32) float32 { return dot32(x, y) }

// Sum returns the sum of the elements.
func (x FP16) Sum() float32 { return sum(x) }

// Norm returns the Euclidean length.
func (x FP16) Norm() float32 { return norm(x) }

func (x FP16) cosine(y FP16) float32 { return cosine(x, y) }

// Quadrance returns the squared Euclidean (L2) distance to a vector or []float32.
func (x FP16) Quadrance[Y operand](y Y) float32 { return Quadrance(x, y) }

func (x FP16) distance(y FP16) float32 { return distanceSquared(x, y) }

// MinMax returns both extrema. Empty input panics.
func (x FP16) MinMax() (float32, float32) { return minMax(x) }

// Scale multiplies all values by factor in place.
func (x FP16) Scale(factor float32) { scale(x, factor) }

// Normalize writes a unit vector into dst, or zeros for a zero vector.
func (x FP16) Normalize(dst []float32) { normalize(dst, x) }

func similarity(xy, xx, yy float64) float32 {
	return float32(min(1.0, max(-1.0, xy/math.Sqrt(xx*yy))))
}

// All returns an iterator over indexes and decoded values in order.
func (x FP4) All() iter.Seq2[int, float32] {
	return func(yield func(int, float32) bool) {
		for i := range x.Len() {
			if !yield(i, x.At(i)) {
				return
			}
		}
	}
}

// All returns an iterator over indexes and decoded values in order.
func (x FP8) All() iter.Seq2[int, float32] {
	return func(yield func(int, float32) bool) {
		for i := range x.Len() {
			if !yield(i, x.At(i)) {
				return
			}
		}
	}
}

// All returns an iterator over indexes and decoded values in order.
func (x FP16) All() iter.Seq2[int, float32] {
	return func(yield func(int, float32) bool) {
		for i := range x.Len() {
			if !yield(i, x.At(i)) {
				return
			}
		}
	}
}
