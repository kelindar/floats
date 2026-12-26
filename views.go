package floats

import (
	"bytes"
	"slices"
	"unsafe"
)

// storage isolates the vector from any trailing bytes in a shared buffer.
func storage(size int, src [][]byte) []byte {
	switch len(src) {
	case 0:
		return make([]byte, size)
	case 1:
		if len(src[0]) < size {
			panic("floats: short vector buffer")
		}
		return src[0][:size:size]
	default:
		panic("floats: expected at most one vector buffer")
	}
}

// rawBytes borrows the native representation of pointer-free elements.
func rawBytes[T Float8 | Float16](x []T) []byte {
	var zero T
	return unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(x))), len(x)*int(unsafe.Sizeof(zero)))
}

// Bytes returns the underlying bytes. Writes change x.
func (x FP8) Bytes() []byte { return rawBytes(x) }

// Bytes returns the underlying bytes in native byte order. Writes change x.
func (x FP16) Bytes() []byte { return rawBytes(x) }

// Clone copies the packed bytes, including any unused high nibble.
func (x FP4) Clone() FP4 { return NewFP4(x.n, bytes.Clone(x.data)) }

// Clone returns an independent copy of x.
func (x FP8) Clone() FP8 { return slices.Clone(x) }

// Clone returns an independent copy of x.
func (x FP16) Clone() FP16 { return slices.Clone(x) }

// Slice borrows x[start:end]. Nonempty views must begin on an even index
// and end on an even index or at Len. Invalid bounds panic.
func (x FP4) Slice(start, end int) FP4 {
	switch {
	case uint(end) > uint(x.n) || uint(start) > uint(end):
		panic("floats: slice bounds out of range")
	case start == end:
		return FP4{}
	case start%2 != 0 || end%2 != 0 && end != x.n:
		panic("floats: slice splits a packed byte")
	}
	return NewFP4(end-start, x.data[start/2:])
}

// Slice borrows x[start:end] with no spare capacity. Invalid bounds panic.
func (x FP8) Slice(start, end int) FP8 {
	return x[:len(x):len(x)][start:end:end]
}

// Slice borrows x[start:end] with no spare capacity. Invalid bounds panic.
func (x FP16) Slice(start, end int) FP16 {
	return x[:len(x):len(x)][start:end:end]
}

// EqualBits compares lengths and packed bytes, including any unused high nibble.
func (x FP4) EqualBits(y FP4) bool { return x.n == y.n && bytes.Equal(x.data, y.data) }

// EqualBits compares all encoded bytes, distinguishing signed zeros and NaN signs.
func (x FP8) EqualBits(y FP8) bool { return bytes.Equal(x.Bytes(), y.Bytes()) }

// EqualBits compares all encoded words, distinguishing signed zeros and NaN payloads.
func (x FP16) EqualBits(y FP16) bool { return bytes.Equal(x.Bytes(), y.Bytes()) }

// Equal compares decoded values, ignoring zero signs and any unused high nibble.
func (x FP4) Equal(y FP4) bool {
	if x.n != y.n {
		return false
	}
	n, ok := equalVector(x.data, y.data, x.n&^31, 4)
	return ok && x.equalTail(y, n)
}

func (x FP4) equalTail(y FP4, n int) bool {
	for i := n; i < x.n; i++ {
		if nibble(x.data, i) != nibble(y.data, i) {
			return false
		}
	}
	return true
}

// Equal compares decoded values. Signed zeros compare equal and NaNs compare unequal.
func (x FP8) Equal(y FP8) bool {
	if len(x) != len(y) {
		return false
	}
	n, ok := equalVector(x.Bytes(), y.Bytes(), len(x)&^15, 8)
	return ok && slices.EqualFunc(x[n:], y[n:], func(a, b Float8) bool { return a.Float32() == b.Float32() })
}

// Equal compares decoded values. Signed zeros compare equal and NaNs compare unequal.
func (x FP16) Equal(y FP16) bool {
	if len(x) != len(y) {
		return false
	}
	n, ok := equalVector(x.Bytes(), y.Bytes(), len(x)&^7, 16)
	return ok && slices.EqualFunc(x[n:], y[n:], func(a, b Float16) bool { return a.Float32() == b.Float32() })
}
