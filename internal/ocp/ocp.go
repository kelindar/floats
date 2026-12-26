// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

// Package ocp implements E2M1 and E4M3FN conversions and E2M1 arithmetic.
package ocp

import "math"

// Encode4 rounds IEEE binary32 bits to E2M1. NaNs map to signed zero.
func Encode4(b uint32) uint8 {
	s := uint8(b>>28) & 8
	a := b & 0x7fffffff
	switch {
	case a > 0x7f800000:
		return s
	case a >= 0x40c00000:
		return s | 7
	case a < 0x3f800000:
		return s | uint8(math.Float32bits(math.Float32frombits(a)+0x1p22))
	}
	return s | uint8((a-0x3f000000+0x1fffff+(a>>22&1))>>22)
}

// Encode8 rounds IEEE binary32 bits to E4M3FN, preserving the sign of NaNs.
func Encode8(b uint32) uint8 {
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
	return uint8(b>>24&128 | v)
}

// Every pair of E2M1 inputs fits in a byte. Precompute arithmetic with
// the same float32 intermediates and rounding as the wider formats.
var (
	add4, sub4, mul4, div4 [256]uint8
	sqrt4                  [16]uint8
	table4                 = [16]float32{0, .5, 1, 1.5, 2, 3, 4, 6, math.Float32frombits(1 << 31), -.5, -1, -1.5, -2, -3, -4, -6}
	table8                 [256]float32
)

func init() {
	for i, x := range table4 {
		sqrt4[i] = Encode4(math.Float32bits(float32(math.Sqrt(float64(x)))))
		for j, y := range table4 {
			k := i<<4 | j
			add4[k] = Encode4(math.Float32bits(x + y))
			sub4[k] = Encode4(math.Float32bits(x - y))
			mul4[k] = Encode4(math.Float32bits(x * y))
			div4[k] = Encode4(math.Float32bits(x / y))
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
}

// Decode4 widens the low E2M1 nibble.
func Decode4(bits uint8) float32 { return table4[bits&15] }

// Decode8 widens E4M3FN, preserving the sign of NaNs.
func Decode8(bits uint8) float32 { return table8[bits] }
func Add4(x, y uint8) uint8      { return add4[x<<4|y&15] }
func Sub4(x, y uint8) uint8      { return sub4[x<<4|y&15] }
func Mul4(x, y uint8) uint8      { return mul4[x<<4|y&15] }
func Div4(x, y uint8) uint8      { return div4[x<<4|y&15] }
func Sqrt4(x uint8) uint8        { return sqrt4[x&15] }
