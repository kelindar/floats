// Package floats implements OCP E2M1 and E4M3FN, IEEE 754 binary16,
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
	b := math.Float32bits(x)
	s := Float4(b>>28) & 8
	a := b & 0x7fffffff
	switch {
	case a > 0x7f800000:
		return s
	case a >= 0x40c00000:
		return s | 7
	case a < 0x3f800000:
		return s | Float4(math.Float32bits(math.Float32frombits(a)+0x1p22))
	}
	return s | Float4((a-0x3f000000+0x1fffff+(a>>22&1))>>22)
}

// New8 rounds x to E4M3FN, preserving the sign of NaNs.
func New8(x float32) Float8 {
	b := math.Float32bits(x)
	a := b & 0x7fffffff
	// Round normals by adding half a step minus one plus the retained parity.
	v := (min(a, 0x43e00000) - (0x3c000000 - 0x7ffff) + (a >> 20 & 1)) >> 20
	// At this offset a float32 step equals a subnormal step in the target format.
	sub := math.Float32bits(math.Float32frombits(a) + 0x1p14)
	if a < 0x3c800000 {
		v = sub
	}
	if a > 0x7f800000 {
		v = 127
	}
	return Float8(b>>24&128 | v)
}

// New16 rounds x to binary16. Overflow produces infinity and NaNs are quieted.
func New16(x float32) Float16 {
	b := math.Float32bits(x)
	a := b & 0x7fffffff
	switch {
	case a < 0x38800000:
		// At 0.5 the float32 spacing equals one binary16 subnormal step.
		a = math.Float32bits(math.Float32frombits(a) + 0.5)
	case a >= 0x47800000:
		if a > 0x7f800000 {
			a = 0x7e00 | (a >> 13 & 1023)
		} else {
			a = 0x7c00
		}
	default:
		// Add half a unit minus one, plus the parity of the retained bit.
		a = (a - (0x38000000 - 0xfff) + (a >> 13 & 1)) >> 13
	}
	return Float16(b>>16&0x8000 | a)
}

// Every pair of E2M1 inputs fits in a byte. Precompute arithmetic with
// the same float32 intermediates and rounding as the wider formats.
var (
	add4, sub4, mul4, div4 [256]Float4
	sqrt4                  [16]Float4
	table4                 = [16]float32{0, .5, 1, 1.5, 2, 3, 4, 6, math.Float32frombits(1 << 31), -.5, -1, -1.5, -2, -3, -4, -6}
	table8                 [256]float32
	table16                [65536]float32
)

func init() {
	for i, x := range table4 {
		sqrt4[i] = New4(float32(math.Sqrt(float64(x))))
		for j, y := range table4 {
			k := i<<4 | j
			add4[k] = New4(x + y)
			sub4[k] = New4(x - y)
			mul4[k] = New4(x * y)
			div4[k] = New4(x / y)
		}
	}

	for i := range table8 {
		a := uint32(i & 127)
		v := (a + 120*8) << 20
		switch {
		case a < 8:
			v = math.Float32bits(float32(a) * 0x1p-9)
		case a == 127:
			v = 0x7fc00000
		}
		table8[i] = math.Float32frombits(v | uint32(i&128)<<24)
	}
	for i := range table16 {
		a := uint32(i & 32767)
		v := (a + 112*1024) << 13
		switch {
		case a < 1024:
			v = math.Float32bits(float32(a) * 0x1p-24)
		case a == 0x7c00:
			v = 0x7f800000
		case a > 0x7c00:
			v = 0x7fc00000 | a<<13
		}
		table16[i] = math.Float32frombits(v | uint32(i&32768)<<16)
	}
}

// IsInf reports whether x is infinite with the requested sign, or either sign for zero.
func (x Float16) IsInf(sign int) bool { return x == 0x7c00 && sign >= 0 || x == 0xfc00 && sign <= 0 }

// IsQuietNaN reports whether x is a quiet NaN.
func (x Float16) IsQuietNaN() bool { return x&0x7e00 == 0x7e00 }

// FromBits4 interprets the low 4 bits of b as a Float4.
func FromBits4(b uint8) Float4 { return Float4(b & 15) }

// Bits returns the encoded bits.
func (x Float4) Bits() uint8 { return uint8(x & 15) }

// Float32 widens x exactly, quieting signaling NaNs.
func (x Float4) Float32() float32 { return table4[x&15] }

// Signbit reports whether the sign bit is set.
func (x Float4) Signbit() bool { return x&8 != 0 }

// IsNaN reports whether x is a NaN.
func (x Float4) IsNaN() bool { return false }

// IsFinite reports whether x is finite.
func (x Float4) IsFinite() bool { return true }

// IsNormal reports whether x is finite, nonzero and not subnormal.
func (x Float4) IsNormal() bool { return x&7-2 < 6 }
func (x Float4) String() string { return strconv.FormatFloat(float64(x.Float32()), 'f', -1, 32) }

// FromBits8 interprets the low 8 bits of b as a Float8.
func FromBits8(b uint8) Float8 { return Float8(b) }

// Bits returns the encoded bits.
func (x Float8) Bits() uint8 { return uint8(x) }

// Float32 widens x exactly, quieting signaling NaNs.
func (x Float8) Float32() float32 { return table8[x] }

// Signbit reports whether the sign bit is set.
func (x Float8) Signbit() bool { return x&128 != 0 }

// IsNaN reports whether x is a NaN.
func (x Float8) IsNaN() bool { return x&127 == 127 }

// IsFinite reports whether x is finite.
func (x Float8) IsFinite() bool { return x&127 < 127 }

// IsNormal reports whether x is finite, nonzero and not subnormal.
func (x Float8) IsNormal() bool { return x&127-8 < 119 }
func (x Float8) String() string { return strconv.FormatFloat(float64(x.Float32()), 'f', -1, 32) }

// FromBits16 interprets the low 16 bits of b as a Float16.
func FromBits16(b uint16) Float16 { return Float16(b) }

// Bits returns the encoded bits.
func (x Float16) Bits() uint16 { return uint16(x) }

// Float32 widens x exactly, quieting signaling NaNs.
func (x Float16) Float32() float32 { return table16[x] }

// Signbit reports whether the sign bit is set.
func (x Float16) Signbit() bool { return x&32768 != 0 }

// IsNaN reports whether x is a NaN.
func (x Float16) IsNaN() bool { return x&32767 > 0x7c00 }

// IsFinite reports whether x is finite.
func (x Float16) IsFinite() bool { return x&32767 < 31744 }

// IsNormal reports whether x is finite, nonzero and not subnormal.
func (x Float16) IsNormal() bool { return x&32767-1024 < 30720 }
func (x Float16) String() string { return strconv.FormatFloat(float64(x.Float32()), 'f', -1, 32) }

// Add returns x + y rounded to Float4.
func (x Float4) Add(y Float4) Float4 { return add4[x<<4|y&15] }

// Sub returns x - y rounded to Float4.
func (x Float4) Sub(y Float4) Float4 { return sub4[x<<4|y&15] }

// Mul returns x * y rounded to Float4.
func (x Float4) Mul(y Float4) Float4 { return mul4[x<<4|y&15] }

// Div returns x / y rounded to Float4.
func (x Float4) Div(y Float4) Float4 { return div4[x<<4|y&15] }

// Abs returns the magnitude of x.
func (x Float4) Abs() Float4 { return x & 7 }

// Sqrt returns the square root of x rounded to Float4.
func (x Float4) Sqrt() Float4 { return sqrt4[x&15] }

// Add returns x + y rounded to Float8.
func (x Float8) Add(y Float8) Float8 { return New8(x.Float32() + y.Float32()) }

// Sub returns x - y rounded to Float8.
func (x Float8) Sub(y Float8) Float8 { return New8(x.Float32() - y.Float32()) }

// Mul returns x * y rounded to Float8.
func (x Float8) Mul(y Float8) Float8 { return New8(x.Float32() * y.Float32()) }

// Div returns x / y rounded to Float8.
func (x Float8) Div(y Float8) Float8 { return New8(x.Float32() / y.Float32()) }

// Abs returns the magnitude of x.
func (x Float8) Abs() Float8 { return x & 127 }

// Sqrt returns the square root of x rounded to Float8.
func (x Float8) Sqrt() Float8 { return New8(float32(math.Sqrt(float64(x.Float32())))) }

// Add returns x + y rounded to Float16.
func (x Float16) Add(y Float16) Float16 { return New16(x.Float32() + y.Float32()) }

// Sub returns x - y rounded to Float16.
func (x Float16) Sub(y Float16) Float16 { return New16(x.Float32() - y.Float32()) }

// Mul returns x * y rounded to Float16.
func (x Float16) Mul(y Float16) Float16 { return New16(x.Float32() * y.Float32()) }

// Div returns x / y rounded to Float16.
func (x Float16) Div(y Float16) Float16 { return New16(x.Float32() / y.Float32()) }

// Abs returns the magnitude of x.
func (x Float16) Abs() Float16 { return x & 32767 }

// Sqrt returns the square root of x rounded to Float16.
func (x Float16) Sqrt() Float16 { return New16(float32(math.Sqrt(float64(x.Float32())))) }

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
