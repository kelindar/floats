// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

// Package ggml implements portable arithmetic on raw GGML Q4_0 and Q8_0
// blocks. Callers validate lengths and supply the code width (4 or 8).
package ggml

import (
	"encoding/binary"
	"iter"
	"math"

	"github.com/kelindar/floats/internal/half"
)

const BlockSize = 32

func ReadScale(b []byte) float32 { return half.Decode(binary.LittleEndian.Uint16(b)) }

func Code(b []byte, i, w int) int {
	if w == 8 {
		return int(int8(b[2+i]))
	}
	return Code4(b, i)
}

// Bit 4 selects the high nibble for the second half of a block.
func Code4(b []byte, i int) int {
	return int(b[2+(i&15)]>>uint((i&16)>>2)&15) - 8
}

func All(x []byte, w int) iter.Seq2[int, float32] {
	return func(yield func(int, float32) bool) {
		stride := 2 + w*4
		for j := 0; j < len(x); j += stride {
			b := x[j : j+stride]
			s := ReadScale(b)
			for i := range BlockSize {
				if !yield(j/stride*32+i, s*float32(Code(b, i, w))) {
					return
				}
			}
		}
	}
}

// GGML chooses codes using the original float32 scale. Rounding it
// to half before computing the reciprocal changes decision boundaries.
func Encode(dst []byte, src []float32, w int) {
	stride := 2 + 4*w
	for len(src) > 0 {
		b, v := dst[:stride], src[:32]
		dst, src = dst[stride:], src[32:]
		var peak float32
		var mag uint32
		if w == 8 {
			// Q8 needs only the magnitude. Integer max also propagates
			// any nonfinite input to the block check below.
			for _, a := range v {
				mag = max(mag, math.Float32bits(a)&0x7fffffff)
			}
			if mag == 0 {
				clear(b)
				continue
			}
		} else {
			for _, a := range v {
				if ab := math.Float32bits(a) & 0x7fffffff; ab > mag {
					mag, peak = ab, a
				}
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
		binary.LittleEndian.PutUint16(b, half.EncodeBits(math.Float32bits(d)))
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
			b = b[:34]
			for i, a := range v {
				// The product is binary32 in [-127,127]. Adding
				// signed 0.5 in double preserves its side of every tie.
				v := float64(a * inv)
				b[i+2] = byte(int8(v + math.Copysign(.5, v)))
			}
		}
	}
}

func Decode(dst []float32, src []byte, w int) {
	for len(dst) > 0 {
		s := ReadScale(src)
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

func Scale(x []byte, factor float32, w int) {
	for b := x; len(b) > 0; b = b[2+4*w:] {
		binary.LittleEndian.PutUint16(b, half.EncodeBits(math.Float32bits(ReadScale(b)*factor)))
	}
}

func Equal(x []byte, y []byte, w int) bool {
	for a := x; len(a) > 0; a = a[2+4*w:] {
		s, t := ReadScale(a), ReadScale(y)
		for i := range BlockSize {
			if s*float32(Code(a, i, w)) != t*float32(Code(y, i, w)) {
				return false
			}
		}
		y = y[2+4*w:]
	}
	return true
}

func Sum(x []byte, w int) float32 {
	var sum float64
	for b := x; len(b) > 0; b = b[2+4*w:] {
		s := float64(ReadScale(b))
		for i := range BlockSize {
			sum += s * float64(Code(b, i, w))
		}
	}
	return float32(sum)
}

func Extrema(x []byte, w int) (float32, float32) {
	lo, hi := float32(math.Inf(1)), float32(math.Inf(-1))
	for _, v := range All(x, w) {
		lo = min(lo, v)
		hi = max(hi, v)
	}
	return lo, hi
}

func Axpy(x []byte, dst []float32, alpha float32, w int) {
	for i, v := range All(x, w) {
		dst[i] += float32(alpha * v)
	}
}
