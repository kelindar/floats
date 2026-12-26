package floats

import (
	"bytes"
	"encoding/binary"
	"errors"
	"iter"
	"math"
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

func qScale(b []byte) float32 { return FromBits16(binary.LittleEndian.Uint16(b)).Float32() }

func qCode(b []byte, i, w int) int {
	if w == 8 {
		return int(int8(b[2+i]))
	}
	return q4Code(b, i)
}

// Bit 4 selects the high nibble for the second half of a block.
func q4Code(b []byte, i int) int {
	return int(b[2+(i&15)]>>uint((i&16)>>2)&15) - 8
}

func (x qBlocks) block(i, stride int) []byte {
	if uint(i) >= uint(len(x.data)/stride*32) {
		panic("floats: index out of range")
	}
	return x.data[i/32*stride:]
}

func (x qBlocks) all(w int) iter.Seq2[int, float32] {
	return func(yield func(int, float32) bool) {
		stride := 2 + w*4
		for j := 0; j < len(x.data); j += stride {
			b := x.data[j : j+stride]
			s := qScale(b)
			for i := range QBlockSize {
				if !yield(j/stride*32+i, s*float32(qCode(b, i, w))) {
					return
				}
			}
		}
	}
}

func (x qBlocks) encode(src []float32, w int) {
	if len(src) != x.blocks(w)*QBlockSize {
		panic("floats: unequal lengths")
	}
	if len(src) > 0 && !qEncodeVector(x.data, src, w) {
		qEncode(x.data, src, w)
	}
}

func (x qBlocks) decode(dst []float32, w int) {
	n := x.blocks(w) * QBlockSize
	if len(dst) < n {
		panic("floats: short destination")
	}
	if n > 0 && !qDecodeVector(dst[:n], x.data, w) {
		qDecode(dst[:n], x.data, w)
	}
}

// GGML chooses codes using the original float32 scale. Rounding it
// to half before computing the reciprocal changes decision boundaries.
func qEncode(dst []byte, src []float32, w int) {
	stride := 2 + 4*w
	for len(src) > 0 {
		b, v := dst[:stride], src[:32]
		dst, src = dst[stride:], src[32:]
		var peak float32
		var mag uint32
		for _, a := range v {
			if ab := math.Float32bits(a) & 0x7fffffff; ab > mag {
				mag, peak = ab, a
			}
		}
		if mag >= 0x7f800000 {
			binary.LittleEndian.PutUint16(b, 0x7e00)
			clear(b[2:])
			continue
		}
		d := peak / -8
		if w == 8 {
			d = math.Float32frombits(mag) / 127
		}
		binary.LittleEndian.PutUint16(b, New16(d).Bits())
		var inv float32
		if d != 0 {
			inv = 1 / d
			if math.IsInf(float64(inv), 0) {
				inv = 0
			}
		}
		if w == 4 {
			for i := range 16 {
				// Explicit rounding prevents fusion of the multiply and offset.
				a := min(15, int(float32(v[i]*inv)+8.5))
				c := min(15, int(float32(v[i+16]*inv)+8.5))
				b[i+2] = byte(a | c<<4)
			}
		} else {
			for i, a := range v {
				// The product is binary32 in [-127,127]. Adding
				// signed 0.5 in double preserves its side of every tie.
				v := float64(a * inv)
				b[i+2] = byte(int8(v + math.Copysign(.5, v)))
			}
		}
	}
}

func qDecode(dst []float32, src []byte, w int) {
	for len(dst) > 0 {
		s := qScale(src)
		if w == 4 {
			for i, c := range src[2:18] {
				dst[i] = float32(int(c&15)-8) * s
				dst[i+16] = float32(int(c>>4)-8) * s
			}
		} else {
			for i, c := range src[2:34] {
				dst[i] = float32(int8(c)) * s
			}
		}
		dst, src = dst[32:], src[2+4*w:]
	}
}

// SizeQ4 returns the storage for n elements. Invalid lengths panic.
func SizeQ4(n int) int { return qSize(n, 18) }

// NewQ4 allocates n zero elements or borrows the first SizeQ4(n) bytes
// of one buffer without clearing them. n must be a nonnegative multiple
// of QBlockSize. Invalid lengths, short or multiple buffers panic.
func NewQ4(n int, src ...[]byte) Q4 { return Q4{storage(SizeQ4(n), src)} }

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
	return qScale(b) * float32(q4Code(b, i))
}

// All yields indexes and decoded values in order.
func (x Q4) All() iter.Seq2[int, float32] { return qBlocks(x).all(4) }

// Encode quantizes exactly Len values. A nonfinite value marks its block NaN.
func (x Q4) Encode(src []float32) { qBlocks(x).encode(src, 4) }

// Decode writes Len values into dst. A short destination panics before writing.
func (x Q4) Decode(dst []float32) { qBlocks(x).decode(dst, 4) }

// Equal compares decoded values. Signed zeros compare equal and NaNs unequal.
func (x Q4) Equal(y Q4) bool { return qBlocks(x).equal(y.data, 4) }

// EqualBits compares all block bytes including scales.
func (x Q4) EqualBits(y Q4) bool { return bytes.Equal(x.data, y.data) }

// MarshalBinary copies the raw GGML blocks without framing.
func (x Q4) MarshalBinary() ([]byte, error) { return x.AppendBinary(nil) }

// AppendBinary appends the raw GGML blocks to dst.
func (x Q4) AppendBinary(dst []byte) ([]byte, error) { return append(dst, x.data...), nil }

// UnmarshalBinary replaces x with a copy. Invalid lengths leave x unchanged.
func (x *Q4) UnmarshalBinary(src []byte) error { return (*qBlocks)(x).unmarshal(src, 18) }

// Dot returns the inner product with an equal-length vector.
func (x Q4) Dot(y Q4) float32 {
	d, _, _ := qBlocks(x).reduce(y.data, nil, 4, qDot)
	return float32(d)
}

// Dot32 returns the inner product with an equal-length query.
func (x Q4) Dot32(y []float32) float32 {
	d, _, _ := qBlocks(x).reduce(nil, y, 4, qDot32)
	return float32(d)
}

// DotNorm32 returns x·y and x·x in one pass.
func (x Q4) DotNorm32(y []float32) (dot, norm2 float32) {
	d, n, _ := qBlocks(x).reduce(nil, y, 4, qDotNorm32)
	return float32(d), float32(n)
}

// Cosine returns cosine similarity, or NaN for a zero norm.
func (x Q4) Cosine(y Q4) float32 { return similarity(qBlocks(x).reduce(y.data, nil, 4, qCosine)) }

// Cosine32 returns cosine similarity with a query, or NaN for a zero norm.
func (x Q4) Cosine32(y []float32) float32 { return similarity(qBlocks(x).reduce(nil, y, 4, qCosine32)) }

// DistanceSquared returns the squared Euclidean distance.
func (x Q4) DistanceSquared(y Q4) float32 {
	d, _, _ := qBlocks(x).reduce(y.data, nil, 4, qDistance)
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

// NewQ8 allocates n zero elements or borrows the first SizeQ8(n) bytes
// of one buffer without clearing them. n must be a nonnegative multiple
// of QBlockSize. Invalid lengths, short or multiple buffers panic.
func NewQ8(n int, src ...[]byte) Q8 { return Q8{storage(SizeQ8(n), src)} }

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
	return qScale(b) * float32(int8(b[2+i%32]))
}

// All yields indexes and decoded values in order.
func (x Q8) All() iter.Seq2[int, float32] { return qBlocks(x).all(8) }

// Encode quantizes exactly Len values. A nonfinite value marks its block NaN.
func (x Q8) Encode(src []float32) { qBlocks(x).encode(src, 8) }

// Decode writes Len values into dst. A short destination panics before writing.
func (x Q8) Decode(dst []float32) { qBlocks(x).decode(dst, 8) }

// Equal compares decoded values. Signed zeros compare equal and NaNs unequal.
func (x Q8) Equal(y Q8) bool { return qBlocks(x).equal(y.data, 8) }

// EqualBits compares all block bytes including scales.
func (x Q8) EqualBits(y Q8) bool { return bytes.Equal(x.data, y.data) }

// MarshalBinary copies the raw GGML blocks without framing.
func (x Q8) MarshalBinary() ([]byte, error) { return x.AppendBinary(nil) }

// AppendBinary appends the raw GGML blocks to dst.
func (x Q8) AppendBinary(dst []byte) ([]byte, error) { return append(dst, x.data...), nil }

// UnmarshalBinary replaces x with a copy. Invalid lengths leave x unchanged.
func (x *Q8) UnmarshalBinary(src []byte) error { return (*qBlocks)(x).unmarshal(src, 34) }

// Dot returns the inner product with an equal-length vector.
func (x Q8) Dot(y Q8) float32 {
	d, _, _ := qBlocks(x).reduce(y.data, nil, 8, qDot)
	return float32(d)
}

// Dot32 returns the inner product with an equal-length query.
func (x Q8) Dot32(y []float32) float32 {
	d, _, _ := qBlocks(x).reduce(nil, y, 8, qDot32)
	return float32(d)
}

// DotNorm32 returns x·y and x·x in one pass.
func (x Q8) DotNorm32(y []float32) (dot, norm2 float32) {
	d, n, _ := qBlocks(x).reduce(nil, y, 8, qDotNorm32)
	return float32(d), float32(n)
}

// Cosine returns cosine similarity, or NaN for a zero norm.
func (x Q8) Cosine(y Q8) float32 { return similarity(qBlocks(x).reduce(y.data, nil, 8, qCosine)) }

// Cosine32 returns cosine similarity with a query, or NaN for a zero norm.
func (x Q8) Cosine32(y []float32) float32 { return similarity(qBlocks(x).reduce(nil, y, 8, qCosine32)) }

// DistanceSquared returns the squared Euclidean distance.
func (x Q8) DistanceSquared(y Q8) float32 {
	d, _, _ := qBlocks(x).reduce(y.data, nil, 8, qDistance)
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
