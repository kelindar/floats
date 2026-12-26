package floats

import (
	"encoding/binary"
	"errors"
	"math"
	"slices"
)

// MarshalBinary returns the little-endian uint64 element count followed by
// the packed bytes. An unused final high nibble is preserved.
func (x FP4) MarshalBinary() ([]byte, error) { return x.AppendBinary(nil) }

// AppendBinary appends the FP4 encoding to dst without retaining it.
// The appended region must not overlap x.
func (x FP4) AppendBinary(dst []byte) ([]byte, error) {
	dst = slices.Grow(dst, 8+len(x.data))
	dst = binary.LittleEndian.AppendUint64(dst, uint64(x.n))
	return append(dst, x.data...), nil
}

// UnmarshalBinary replaces x with an independent copy of the encoded vector.
// An invalid length leaves x unchanged.
func (x *FP4) UnmarshalBinary(src []byte) error {
	if len(src) < 8 {
		return errors.New("floats: missing FP4 element count")
	}
	n := binary.LittleEndian.Uint64(src)
	data := src[8:]
	if n > math.MaxInt || n/2+n%2 != uint64(len(data)) {
		return errors.New("floats: invalid FP4 payload length")
	}

	*x = WrapFP4(slices.Clone(data), int(n))
	return nil
}

// MarshalBinary returns a copy of the E4M3FN bytes.
func (x FP8) MarshalBinary() ([]byte, error) { return x.AppendBinary(nil) }

// AppendBinary appends the E4M3FN bytes to dst without retaining it.
func (x FP8) AppendBinary(dst []byte) ([]byte, error) {
	return append(dst, x.Bytes()...), nil
}

// UnmarshalBinary replaces x with an independent copy of the E4M3FN bytes.
func (x *FP8) UnmarshalBinary(src []byte) error {
	*x = WrapFP8(slices.Clone(src))
	return nil
}

// MarshalBinary returns the binary16 words in little-endian order.
func (x FP16) MarshalBinary() ([]byte, error) { return x.AppendBinary(nil) }

// AppendBinary appends little-endian binary16 words to dst without retaining it.
// The appended region must not overlap x.
func (x FP16) AppendBinary(dst []byte) ([]byte, error) {
	dst = slices.Grow(dst, 2*len(x))
	for _, word := range x {
		dst = binary.LittleEndian.AppendUint16(dst, word.Bits())
	}
	return dst, nil
}

// UnmarshalBinary replaces x with an independent copy of the little-endian
// binary16 words. An odd byte count leaves x unchanged and returns an error.
func (x *FP16) UnmarshalBinary(src []byte) error {
	if len(src)%2 != 0 {
		return errors.New("floats: incomplete binary16 word")
	}

	words := NewFP16(len(src) / 2)
	for i := range words {
		words[i] = FromBits16(binary.LittleEndian.Uint16(src[2*i:]))
	}
	*x = words
	return nil
}

// MarshalBinary returns all packed E2M1 data followed by all E8M0 scales.
func (x MXFP4) MarshalBinary() ([]byte, error) { return x.AppendBinary(nil) }

// AppendBinary appends the MXFP4 encoding to dst without retaining it.
// The appended region must not overlap x. Invalid storage leaves dst unchanged.
func (x MXFP4) AppendBinary(dst []byte) ([]byte, error) {
	return mxBlocks(x).appendBinary(dst, 4)
}

// UnmarshalBinary replaces x with independent storage. Each block contributes
// 16 data bytes and one scale byte. An invalid length leaves x unchanged.
func (x *MXFP4) UnmarshalBinary(src []byte) error {
	return (*mxBlocks)(x).unmarshalBinary(src, 4)
}

// MarshalBinary returns all E4M3FN data followed by all E8M0 scales.
func (x MXFP8) MarshalBinary() ([]byte, error) { return x.AppendBinary(nil) }

// AppendBinary appends the MXFP8 encoding to dst without retaining it.
// The appended region must not overlap x. Invalid storage leaves dst unchanged.
func (x MXFP8) AppendBinary(dst []byte) ([]byte, error) {
	return mxBlocks(x).appendBinary(dst, 8)
}

// UnmarshalBinary replaces x with independent storage. Each block contributes
// 32 data bytes and one scale byte. An invalid length leaves x unchanged.
func (x *MXFP8) UnmarshalBinary(src []byte) error {
	return (*mxBlocks)(x).unmarshalBinary(src, 8)
}

func (x mxBlocks) appendBinary(dst []byte, width int) ([]byte, error) {
	stride := width * 4
	if len(x.Data)%stride != 0 || len(x.Data)/stride != len(x.Scales) {
		return dst, errors.New("floats: invalid MX block storage")
	}

	dst = slices.Grow(dst, len(x.Data)+len(x.Scales))
	dst = append(dst, x.Data...)
	return append(dst, rawBytes(x.Scales)...), nil
}

// A packed MXFP4 payload can fit in a slice even when its element count
// exceeds the range of int on a 32-bit system.
func mxBinaryLen(size, width int) (int, bool) {
	stride := width*4 + 1
	blocks := size / stride
	if size%stride != 0 || blocks > math.MaxInt/MXBlockSize {
		return 0, false
	}
	return blocks * MXBlockSize, true
}

func (x *mxBlocks) unmarshalBinary(src []byte, width int) error {
	n, ok := mxBinaryLen(len(src), width)
	if !ok {
		return errors.New("floats: invalid MX payload length")
	}

	out := newMX(n, width)
	copy(out.Data, src)
	copy(rawBytes(out.Scales), src[len(out.Data):])
	*x = out
	return nil
}
