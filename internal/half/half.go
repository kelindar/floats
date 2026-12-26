// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

// Package half converts between IEEE binary16 bits and float32.
package half

import "math"

// EncodeBits rounds IEEE binary32 bits to binary16. Overflow produces infinity and NaNs are quieted.
func EncodeBits(b uint32) uint16 {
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
	return uint16(b>>16&0x8000 | a)
}

var table [65536]float32

// Decode widens binary16, quieting signaling NaNs.
func Decode(bits uint16) float32 { return table[bits] }

func init() {
	for i := range table {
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
		table[i] = math.Float32frombits(v | uint32(i&32768)<<16)
	}
}
