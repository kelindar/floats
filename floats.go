// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

// Package floats implements OCP E2M1 and E4M3FN, IEEE 754 binary16 and binary32,
// and GGML Q4_0 and Q8_0 block vectors. Scalar conversions round to
// nearest, ties to even. The OCP types saturate on overflow.
//
// Q4 and Q8 use 32-element blocks and GGML reference rounding.
// NewQ4 and NewQ8 can borrow raw little-endian tensor storage without
// copying. Keep borrowed buffers valid for the lifetime of all views.
package floats

import (
	"math"
	"strconv"
	"unsafe"

	"github.com/kelindar/floats/internal/half"
	"github.com/kelindar/floats/internal/ocp"
)

// Float4 stores E2M1 in the low nibble. Use FP4 for two values per byte.
type Float4 uint8

// Float8 stores E4M3FN with exponent bias 7 and signed zeros.
type Float8 uint8

// Float16 stores IEEE binary16.
type Float16 uint16

// scalar is an unpacked vector element. FP4 uses packed bytes.
type scalar interface {
	Float8 | Float16
	Float32() float32
}

// The compiler resolves the width for each scalar type, including
// portable loops where a generic method call would dispatch per lane.
func width[T scalar]() int {
	var zero T
	return int(unsafe.Sizeof(zero)) * 8
}

func widen[T scalar](x T) float32 {
	if width[T]() == 8 {
		return Float8(x).Float32()
	}
	return Float16(x).Float32()
}

func roundTo[T scalar](x float32) T {
	if width[T]() == 8 {
		return T(New8(x))
	}
	return T(New16(x))
}

// New4 rounds x to E2M1. NaNs map to signed zero.
func New4(x float32) Float4 {
	return Float4(ocp.Encode4(math.Float32bits(x)))
}

// New8 rounds x to E4M3FN, preserving the sign of NaNs.
func New8(x float32) Float8 {
	return Float8(ocp.Encode8(math.Float32bits(x)))
}

// New16 rounds x to binary16. Overflow produces infinity and NaNs are quieted.
func New16(x float32) Float16 {
	return Float16(half.EncodeBits(math.Float32bits(x)))
}

// IsInf reports whether x is infinite with the requested sign, or either sign for zero.
func (x Float16) IsInf(sign int) bool { return x == 0x7c00 && sign >= 0 || x == 0xfc00 && sign <= 0 }

// FromBits4 interprets the low 4 bits of b as a Float4.
func FromBits4(b uint8) Float4 { return Float4(b & 15) }

// Bits returns the encoded bits.
func (x Float4) Bits() uint8 { return uint8(x & 15) }

// Float32 widens x exactly, quieting signaling NaNs.
func (x Float4) Float32() float32 { return ocp.Decode4(uint8(x)) }

// Signbit reports whether the sign bit is set.
func (x Float4) Signbit() bool { return x&8 != 0 }

// IsNaN reports whether x is a NaN.
func (x Float4) IsNaN() bool { return false }

// IsFinite reports whether x is finite.
func (x Float4) IsFinite() bool { return true }

func (x Float4) String() string { return strconv.FormatFloat(float64(x.Float32()), 'f', -1, 32) }

// FromBits8 interprets the low 8 bits of b as a Float8.
func FromBits8(b uint8) Float8 { return Float8(b) }

// Bits returns the encoded bits.
func (x Float8) Bits() uint8 { return uint8(x) }

// Float32 widens x exactly, quieting signaling NaNs.
func (x Float8) Float32() float32 { return ocp.Decode8(uint8(x)) }

// Signbit reports whether the sign bit is set.
func (x Float8) Signbit() bool { return x&128 != 0 }

// IsNaN reports whether x is a NaN.
func (x Float8) IsNaN() bool { return x&127 == 127 }

// IsFinite reports whether x is finite.
func (x Float8) IsFinite() bool { return x&127 < 127 }

func (x Float8) String() string { return strconv.FormatFloat(float64(x.Float32()), 'f', -1, 32) }

// FromBits16 interprets the low 16 bits of b as a Float16.
func FromBits16(b uint16) Float16 { return Float16(b) }

// Bits returns the encoded bits.
func (x Float16) Bits() uint16 { return uint16(x) }

// Float32 widens x exactly, quieting signaling NaNs.
func (x Float16) Float32() float32 { return half.Decode(uint16(x)) }

// Signbit reports whether the sign bit is set.
func (x Float16) Signbit() bool { return x&32768 != 0 }

// IsNaN reports whether x is a NaN.
func (x Float16) IsNaN() bool { return x&32767 > 0x7c00 }

// IsFinite reports whether x is finite.
func (x Float16) IsFinite() bool { return x&32767 < 31744 }

func (x Float16) String() string { return strconv.FormatFloat(float64(x.Float32()), 'f', -1, 32) }

// Abs returns the magnitude of x.
func (x Float4) Abs() Float4 { return x & 7 }

// Abs returns the magnitude of x.
func (x Float8) Abs() Float8 { return x & 127 }

// Abs returns the magnitude of x.
func (x Float16) Abs() Float16 { return x & 32767 }

// Neg reverses the sign, including for zero.
func (x Float4) Neg() Float4 { return Float4(x.Bits() ^ 8) }

// IsZero reports whether x is positive or negative zero.
func (x Float4) IsZero() bool { return x.Abs() == 0 }

// IsInf always returns false because Float4 cannot encode infinity.
func (x Float4) IsInf(sign int) bool { return false }

// Neg reverses the sign, including for zero.
func (x Float8) Neg() Float8 { return Float8(x.Bits() ^ 128) }

// IsZero reports whether x is positive or negative zero.
func (x Float8) IsZero() bool { return x.Abs() == 0 }

// IsInf always returns false because Float8 cannot encode infinity.
func (x Float8) IsInf(sign int) bool { return false }

// Neg reverses the sign, including for zero.
func (x Float16) Neg() Float16 { return Float16(x.Bits() ^ 32768) }

// IsZero reports whether x is positive or negative zero.
func (x Float16) IsZero() bool { return x.Abs() == 0 }
