package floats

import (
	"bytes"
	"slices"
	"unsafe"
)

// WrapFP16Bytes borrows native-endian binary16 words and panics on an odd
// byte count. On amd64 and arm64 the words are little-endian and may start
// at any byte. On other architectures provide two-byte aligned storage.
// Use FP16.UnmarshalBinary for portable little-endian decoding.
func WrapFP16Bytes(data []byte) FP16 {
	if len(data)%2 != 0 {
		panic("floats: incomplete binary16 word")
	}
	return unsafe.Slice((*Float16)(unsafe.Pointer(unsafe.SliceData(data))), len(data)/2)
}

// WrapMXFP4Bytes borrows all packed E2M1 bytes followed by all E8M0 scales,
// as written by MXFP4.MarshalBinary. It panics on an invalid length.
func WrapMXFP4Bytes(data []byte) MXFP4 { return MXFP4(wrapMXBytes(data, 4)) }

// WrapMXFP8Bytes borrows all E4M3FN bytes followed by all E8M0 scales,
// as written by MXFP8.MarshalBinary. It panics on an invalid length.
func WrapMXFP8Bytes(data []byte) MXFP8 { return MXFP8(wrapMXBytes(data, 8)) }

func wrapMXBytes(data []byte, width int) mxBlocks {
	n, ok := mxBinaryLen(len(data), width)
	if !ok {
		panic("floats: invalid MX payload length")
	}
	return splitMXBytes(data, n)
}

func splitMXBytes(data []byte, n int) mxBlocks {
	blocks := n / MXBlockSize
	end := len(data) - blocks
	scales := unsafe.Slice((*E8M0)(unsafe.Pointer(unsafe.SliceData(data[end:]))), blocks)
	return mxBlocks{Data: data[:end:end], Scales: scales}
}

// rawBytes borrows the native representation of pointer-free elements.
func rawBytes[T Float8 | Float16 | E8M0](x []T) []byte {
	var zero T
	return unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(x))), len(x)*int(unsafe.Sizeof(zero)))
}

// Bytes returns the underlying bytes. Writes change x.
func (x FP8) Bytes() []byte { return rawBytes(x) }

// Bytes returns the underlying bytes in native byte order. Writes change x.
func (x FP16) Bytes() []byte { return rawBytes(x) }

// Bytes returns the underlying payload without the scales. Writes change x.
func (x MXFP4) Bytes() []byte {
	x.Len()
	return x.Data[:len(x.Data):len(x.Data)]
}

// Bytes returns the underlying payload without the scales. Writes change x.
func (x MXFP8) Bytes() []byte {
	x.Len()
	return x.Data[:len(x.Data):len(x.Data)]
}

// Clone copies the packed bytes, including any unused high nibble.
func (x FP4) Clone() FP4 { return WrapFP4(bytes.Clone(x.data), x.n) }

// Clone returns an independent copy of x.
func (x FP8) Clone() FP8 { return slices.Clone(x) }

// Clone returns an independent copy of x.
func (x FP16) Clone() FP16 { return slices.Clone(x) }

// Clone returns an independent copy of the payload and scales.
func (x MXFP4) Clone() MXFP4 {
	return MXFP4{Data: bytes.Clone(x.Bytes()), Scales: slices.Clone(x.Scales)}
}

// Clone returns an independent copy of the payload and scales.
func (x MXFP8) Clone() MXFP8 {
	return MXFP8{Data: bytes.Clone(x.Bytes()), Scales: slices.Clone(x.Scales)}
}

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
	return WrapFP4(x.data[start/2:], end-start)
}

// Slice borrows x[start:end] with no spare capacity. Invalid bounds panic.
func (x FP8) Slice(start, end int) FP8 {
	return x[:len(x):len(x)][start:end:end]
}

// Slice borrows x[start:end] with no spare capacity. Invalid bounds panic.
func (x FP16) Slice(start, end int) FP16 {
	return x[:len(x):len(x)][start:end:end]
}

// Slice borrows x[start:end] including its scales. Invalid bounds or
// bounds that split an MX block panic.
func (x MXFP4) Slice(start, end int) MXFP4 {
	return MXFP4(mxBlocks(x).slice(start, end, 4))
}

// Slice borrows x[start:end] including its scales. Invalid bounds or
// bounds that split an MX block panic.
func (x MXFP8) Slice(start, end int) MXFP8 {
	return MXFP8(mxBlocks(x).slice(start, end, 8))
}

func (x mxBlocks) slice(start, end, w int) mxBlocks {
	n := x.validate(w)
	switch {
	case uint(end) > uint(n) || uint(start) > uint(end):
		panic("floats: slice bounds out of range")
	case start%MXBlockSize != 0 || end%MXBlockSize != 0:
		panic("floats: slice splits an MX block")
	}
	lo, hi := start/MXBlockSize, end/MXBlockSize
	stride := w * 4
	return mxBlocks{x.Data[lo*stride : hi*stride : hi*stride], x.Scales[lo:hi:hi]}
}

// EqualBits compares lengths and packed bytes, including any unused high nibble.
func (x FP4) EqualBits(y FP4) bool { return x.n == y.n && bytes.Equal(x.data, y.data) }

// EqualBits compares all encoded bytes, distinguishing signed zeros and NaN signs.
func (x FP8) EqualBits(y FP8) bool { return bytes.Equal(x.Bytes(), y.Bytes()) }

// EqualBits compares all encoded words, distinguishing signed zeros and NaN payloads.
func (x FP16) EqualBits(y FP16) bool { return bytes.Equal(x.Bytes(), y.Bytes()) }

// EqualBits compares the encoded payload and scale bytes.
func (x MXFP4) EqualBits(y MXFP4) bool {
	return bytes.Equal(x.Bytes(), y.Bytes()) && bytes.Equal(rawBytes(x.Scales), rawBytes(y.Scales))
}

// EqualBits compares the encoded payload and scale bytes.
func (x MXFP8) EqualBits(y MXFP8) bool {
	return bytes.Equal(x.Bytes(), y.Bytes()) && bytes.Equal(rawBytes(x.Scales), rawBytes(y.Scales))
}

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

// Equal compares scaled float32 values. Signed zeros compare equal and NaNs compare unequal.
func (x MXFP4) Equal(y MXFP4) bool { return mxBlocks(x).equal(mxBlocks(y), 4) }

// Equal compares scaled float32 values. Signed zeros compare equal and NaNs compare unequal.
func (x MXFP8) Equal(y MXFP8) bool { return mxBlocks(x).equal(mxBlocks(y), 8) }

func (x mxBlocks) equal(y mxBlocks, w int) bool {
	if x.validate(w) != y.validate(w) {
		return false
	}
	return mxEqualDispatch(x, y, w)
}

func (x mxBlocks) equalPortable(y mxBlocks, w int) bool {
	for b, e := range x.Scales {
		s, t := e.Float32(), y.Scales[b].Float32()
		for i := b * MXBlockSize; i < (b+1)*MXBlockSize; i++ {
			if x.element(i, w)*s != y.element(i, w)*t {
				return false
			}
		}
	}
	return true
}
