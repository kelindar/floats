// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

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

	*x = NewFP4(int(n), slices.Clone(data))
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
	*x = NewFP8(len(src), slices.Clone(src))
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
