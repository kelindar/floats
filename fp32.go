// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

package floats

import (
	"encoding/binary"
	"errors"
	"iter"
	"math"
	"slices"
	"unsafe"
)

// FP32 is a vector of native binary32 values. Converting a []float32
// to FP32 shares its storage, whereas NewFP32(values) copies it.
type FP32 []float32

// SizeFP32 returns the bytes needed for n elements. Invalid lengths panic.
func SizeFP32(n int) int {
	if n < 0 || n > math.MaxInt/4 {
		panic("floats: invalid FP32 length")
	}
	return 4 * n
}

// NewFP32 accepts a length or float32 values. A length allocates a zero
// vector or borrows an existing buffer unchanged. Values are copied into
// new storage or the supplied buffer. Words use native byte order.
// Outside amd64 and arm64, supply four-byte aligned storage.
func NewFP32[T int | []float32](src T, buf ...[]byte) FP32 {
	n, values := vectorInput(src)
	data := storage(SizeFP32(n), buf)
	if n == 0 {
		if data == nil {
			return nil
		}
		return FP32{}
	}
	x := FP32(unsafe.Slice((*float32)(unsafe.Pointer(unsafe.SliceData(data))), n))
	copy(x, values)
	return x
}

// Len returns the number of elements.
func (x FP32) Len() int { return len(x) }

// At returns the value at i.
func (x FP32) At(i int) float32 { return x[i] }

// Set replaces the value at i.
func (x FP32) Set(i int, v float32) { x[i] = v }

// All iterates over indexes and values.
func (x FP32) All() iter.Seq2[int, float32] {
	return func(yield func(int, float32) bool) {
		for i, v := range x {
			if !yield(i, v) {
				return
			}
		}
	}
}

// Bytes borrows the backing storage in native byte order.
func (x FP32) Bytes() []byte { return rawBytes(x) }

// Clone returns an independent copy of x.
func (x FP32) Clone() FP32 { return slices.Clone(x) }

// Slice returns a view with no spare capacity.
func (x FP32) Slice(start, end int) FP32 { return x[:len(x):len(x)][start:end:end] }

// Encode copies an equal-length slice into x.
func (x FP32) Encode(src []float32) {
	if len(x) != len(src) {
		panic("floats: unequal lengths")
	}
	copy(x, src)
}

// Decode copies x into dst, which must have room for all elements.
func (x FP32) Decode(dst []float32) {
	if len(dst) < len(x) {
		panic("floats: short destination")
	}
	copy(dst, x)
}

// Equal compares values. Signed zeros compare equal and NaNs compare unequal.
func (x FP32) Equal(y FP32) bool {
	if len(x) != len(y) {
		return false
	}
	n, ok := equalVector(x.Bytes(), y.Bytes(), len(x)&^7, 32)
	return ok && slices.Equal(x[n:], y[n:])
}

// MarshalBinary returns the binary32 words in little-endian order.
func (x FP32) MarshalBinary() ([]byte, error) { return x.AppendBinary(nil) }

// AppendBinary appends little-endian binary32 words to dst.
func (x FP32) AppendBinary(dst []byte) ([]byte, error) {
	dst = slices.Grow(dst, SizeFP32(len(x)))
	for _, v := range x {
		dst = binary.LittleEndian.AppendUint32(dst, math.Float32bits(v))
	}
	return dst, nil
}

// UnmarshalBinary replaces x with an independent copy of little-endian words.
func (x *FP32) UnmarshalBinary(src []byte) error {
	if len(src)%4 != 0 {
		return errors.New("floats: incomplete binary32 word")
	}
	words := make(FP32, len(src)/4)
	for i := range words {
		words[i] = math.Float32frombits(binary.LittleEndian.Uint32(src[4*i:]))
	}
	*x = words
	return nil
}

// Operation numbers match internal/fpsimd/csrc/single.h.
const (
	singleDot = iota
	singleDotNorm
	singleCosine
	singleDistance
	singleSum
	singleSquares
)

// Accumulate in float64 so the entire binary32 range is safe to square.
func (x FP32) reduce(y []float32, op int) (float64, float64, float64) {
	if len(x) != len(y) {
		panic("floats: unequal lengths")
	}
	n, s := singleVector(x, y, op)
	d, xx, yy := s[0], s[1], s[2]
	for i := n; i < len(x); i++ {
		a, b := float64(x[i]), float64(y[i])
		switch op {
		case singleSum:
			d += a
		case singleSquares:
			d += a * a
		case singleDistance:
			d += (a - b) * (a - b)
		default:
			d += a * b
			if op != singleDot {
				xx += a * a
			}
			if op == singleCosine {
				yy += b * b
			}
		}
	}
	return d, xx, yy
}

func (x FP32) dot32(y []float32) float32 { d, _, _ := x.reduce(y, singleDot); return float32(d) }
func (x FP32) dotNorm32(y []float32) (float32, float32) {
	d, n, _ := x.reduce(y, singleDotNorm)
	return float32(d), float32(n)
}
func (x FP32) cosine32(y []float32) float32 { return similarity(x.reduce(y, singleCosine)) }

// Dot returns the inner product. See [Dot].
func (x FP32) Dot[Y operand](y Y) float32 { return Dot(x, y) }

// DotNorm returns x·y and x·x in one pass. See [DotNorm].
func (x FP32) DotNorm[Y operand](y Y) (dot, norm2 float32) { return DotNorm(x, y) }

// Cosine returns cosine similarity, or NaN for a zero norm. See [Cosine].
func (x FP32) Cosine[Y operand](y Y) float32 { return Cosine(x, y) }

// Quadrance returns the squared Euclidean distance. See [Quadrance].
func (x FP32) Quadrance[Y operand](y Y) float32 { return Quadrance(x, y) }

// Sum returns the sum of the elements.
func (x FP32) Sum() float32    { s, _, _ := x.reduce(x, singleSum); return float32(s) }
func (x FP32) length() float64 { s, _, _ := x.reduce(x, singleSquares); return math.Sqrt(s) }

// Norm returns the Euclidean length.
func (x FP32) Norm() float32 { return float32(x.length()) }

// MinMax returns the extrema or two NaNs if x contains a NaN. Empty input panics.
func (x FP32) MinMax() (float32, float32) {
	if len(x) == 0 {
		panic("floats: empty input")
	}
	n, lo, hi := singleExtrema(x)
	for _, v := range x[n:] {
		lo = min(lo, v)
		hi = max(hi, v)
	}
	if lo != lo || hi != hi {
		nan := float32(math.NaN())
		return nan, nan
	}
	return lo, hi
}

func (x FP32) scaleTo(dst []float32, factor float64) {
	for i := singleScale(dst, x, factor); i < len(x); i++ {
		dst[i] = float32(float64(x[i]) * factor)
	}
}

// Scale multiplies x in place.
func (x FP32) Scale(factor float32) { x.scaleTo(x, float64(factor)) }

// Normalize writes x divided by its length into dst. Zero vectors produce
// zeros. The destination may be x itself, or must be disjoint from x.
func (x FP32) Normalize(dst []float32) {
	if len(dst) < len(x) {
		panic("floats: short destination")
	}
	n := x.length()
	if n == 0 {
		clear(dst[:len(x)])
		return
	}
	x.scaleTo(dst, 1/n)
}

// Axpy adds alpha*x to an equal-length, disjoint float32 destination.
func (x FP32) Axpy(dst []float32, alpha float32) {
	if len(dst) != len(x) {
		panic("floats: unequal lengths")
	}
	for i := singleAxpy(dst, x, alpha); i < len(x); i++ {
		dst[i] += float32(x[i] * alpha)
	}
}
