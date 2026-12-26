package floats

import (
	"bytes"
	"encoding/binary"
	"errors"
	"iter"
	"math"
	"slices"
)

//go:generate go run ./testdata/lloyd

// LMFP4 stores two Gaussian Lloyd-Max indices per byte, low nibble first,
// with one shared float32 scale. The format is specific to this library.
type LMFP4 struct {
	// Keep the two layouts nonconvertible even by an explicit Go cast.
	_ [0]byte
	lm
}

// LMFP8 stores one Gaussian Lloyd-Max index per byte with one shared
// float32 scale. The format is specific to this library.
type LMFP8 struct{ lm }

// A subrange borrows the original scale, which may be unaligned and
// separated from the end of the payload. Only whole views can replace it.
type lm struct {
	data    []byte
	meta    *[4]byte
	n       int
	w       int
	partial bool
}

// SizeLMFP4 returns the packed payload size plus four scale bytes.
func SizeLMFP4(n int) int { return SizeFP4(n) + 4 }

// SizeLMFP8 returns the payload size plus four scale bytes.
func SizeLMFP8(n int) int {
	if n < 0 || n > math.MaxInt-4 {
		panic("floats: invalid LMFP8 length")
	}
	return n + 4
}

// NewLMFP4 allocates n zeros or borrows the first SizeLMFP4(n) bytes
// without clearing them. Invalid lengths, short or multiple buffers panic.
func NewLMFP4(n int, src ...[]byte) LMFP4 {
	return LMFP4{lm: newLM(n, 4, storage(SizeLMFP4(n), src))}
}

// NewLMFP8 allocates n zeros or borrows the first SizeLMFP8(n) bytes
// without clearing them. Invalid lengths, short or multiple buffers panic.
func NewLMFP8(n int, src ...[]byte) LMFP8 {
	return LMFP8{newLM(n, 8, storage(SizeLMFP8(n), src))}
}

func newLM(n, w int, buf []byte) lm {
	end := len(buf) - 4
	return lm{data: buf[:end:end], meta: (*[4]byte)(buf[end:]), n: n, w: w}
}

// Len returns the number of elements, excluding padding.
func (x lm) Len() int { return x.n }

// Bytes borrows the writable indices only. It excludes the shared scale.
func (x lm) Bytes() []byte { return x.data }

func (x lm) bits() uint32 {
	if x.meta == nil {
		return 0
	}
	return binary.LittleEndian.Uint32(x.meta[:])
}

func (x lm) scale() float32 { return math.Float32frombits(x.bits()) }

func (x lm) writable() {
	if x.partial {
		panic("floats: cannot replace shared LM scale through a partial slice")
	}
}

func (x lm) setBits(bits uint32) {
	if x.meta != nil {
		binary.LittleEndian.PutUint32(x.meta[:], bits)
	}
}

// Scale multiplies the shared scale in place, including its sign.
// A nonempty partial slice cannot change its parent's scale and panics.
func (x lm) Scale(factor float32) {
	x.writable()
	x.setBits(math.Float32bits(x.scale() * factor))
}

func (x lm) book() []float32 {
	if x.w == 4 {
		return lmBook4[:]
	}
	return lmBook8[:]
}

func (x lm) index(i int) byte {
	if x.w == 4 {
		return x.data[i/2] >> (4 * (i & 1)) & 15
	}
	return x.data[i]
}

// At returns the decoded value at i.
func (x lm) At(i int) float32 {
	if uint(i) >= uint(x.n) {
		panic("floats: index out of range")
	}
	return x.book()[x.index(i)] * x.scale()
}

// All iterates over decoded values in index order.
func (x lm) All() iter.Seq2[int, float32] {
	return func(yield func(int, float32) bool) {
		s, c := x.scale(), x.book()
		for i := range x.n {
			if !yield(i, c[x.index(i)]*s) {
				return
			}
		}
	}
}

// Slice borrows a range with FP4 byte boundaries. Clone a partial view
// before using Encode, Scale or Convert to write a new scale.
func (x LMFP4) Slice(start, end int) LMFP4 { return LMFP4{lm: x.slice(start, end)} }

// Slice borrows a range. Clone a partial view before using Encode,
// Scale or Convert to write a new scale.
func (x LMFP8) Slice(start, end int) LMFP8 { return LMFP8{x.slice(start, end)} }

func (x lm) slice(start, end int) lm {
	if uint(end) > uint(x.n) || uint(start) > uint(end) {
		panic("floats: slice bounds out of range")
	}
	if start == 0 && end == x.n {
		return x
	}
	if start == end {
		return lm{w: x.w}
	}
	if x.w == 4 {
		x.data = FP4{x.data, x.n}.Slice(start, end).Bytes()
	} else {
		x.data = x.data[start:end:end]
	}
	x.n = end - start
	x.partial = true
	return x
}

// Clone copies the indices, padding and scale into independent storage.
func (x LMFP4) Clone() LMFP4 {
	y := NewLMFP4(x.n)
	y.copyFrom(x.lm)
	return y
}

// Clone copies the indices and scale into independent storage.
func (x LMFP8) Clone() LMFP8 {
	y := NewLMFP8(x.n)
	y.copyFrom(x.lm)
	return y
}

func (x lm) copyFrom(y lm) {
	x.writable()
	copy(x.data, y.data)
	x.setBits(y.bits())
}

// EqualBits compares length, scale bits, indices and padding.
func (x LMFP4) EqualBits(y LMFP4) bool { return x.equalBits(y.lm) }

// EqualBits compares length, scale bits and indices.
func (x LMFP8) EqualBits(y LMFP8) bool { return x.equalBits(y.lm) }

func (x lm) equalBits(y lm) bool {
	return x.n == y.n && x.bits() == y.bits() && bytes.Equal(x.data, y.data)
}

// Equal compares decoded values, ignoring padding.
func (x LMFP4) Equal(y LMFP4) bool { return x.equal(y.lm) }

// Equal compares decoded values.
func (x LMFP8) Equal(y LMFP8) bool { return x.equal(y.lm) }

func (x lm) equal(y lm) bool {
	if x.n != y.n {
		return false
	}
	a, b, c := x.scale(), y.scale(), x.book()
	for i := range x.n {
		if c[x.index(i)]*a != c[y.index(i)]*b {
			return false
		}
	}
	return true
}

// MarshalBinary copies the element count, packed indices and scale.
func (x LMFP4) MarshalBinary() ([]byte, error) { return x.AppendBinary(nil) }

// MarshalBinary copies the indices and scale.
func (x LMFP8) MarshalBinary() ([]byte, error) { return x.AppendBinary(nil) }

// AppendBinary appends the little-endian uint64 length, indices and scale.
func (x LMFP4) AppendBinary(dst []byte) ([]byte, error) {
	dst = slices.Grow(dst, 12+len(x.data))
	dst = binary.LittleEndian.AppendUint64(dst, uint64(x.n))
	return x.appendData(dst), nil
}

// AppendBinary appends the indices and little-endian scale.
func (x LMFP8) AppendBinary(dst []byte) ([]byte, error) {
	return x.appendData(slices.Grow(dst, 4+len(x.data))), nil
}

func (x lm) appendData(dst []byte) []byte {
	return binary.LittleEndian.AppendUint32(append(dst, x.data...), x.bits())
}

// UnmarshalBinary replaces x with an independent copy on success.
func (x *LMFP4) UnmarshalBinary(src []byte) error {
	if len(src) < 12 {
		return errors.New("floats: incomplete LMFP4 vector")
	}
	n := binary.LittleEndian.Uint64(src)
	if n > math.MaxInt || n/2+n%2 != uint64(len(src)-12) {
		return errors.New("floats: invalid LMFP4 payload length")
	}
	*x = NewLMFP4(int(n), slices.Clone(src[8:]))
	return nil
}

// UnmarshalBinary replaces x with an independent copy on success.
func (x *LMFP8) UnmarshalBinary(src []byte) error {
	if len(src) < 4 {
		return errors.New("floats: incomplete LMFP8 scale")
	}
	*x = NewLMFP8(len(src)-4, slices.Clone(src))
	return nil
}
