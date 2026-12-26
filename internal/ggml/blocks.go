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
		var mag, peak uint32
		if w == 4 {
			// Keep both candidates as integer bits so the compiler can
			// select the first signed maximum without a data-dependent jump.
			for _, f := range v {
				x := math.Float32bits(f)
				if a := x & 0x7fffffff; a > mag {
					mag, peak = a, x
				}
			}
		} else {
			// Independent maxima shorten the dependency chain. Nonfinite
			// inputs outrank every finite magnitude in both formats.
			var m0, m1, m2, m3 uint32
			for i := range 8 {
				m0 = max(m0, math.Float32bits(v[i])&0x7fffffff)
				m1 = max(m1, math.Float32bits(v[i+8])&0x7fffffff)
				m2 = max(m2, math.Float32bits(v[i+16])&0x7fffffff)
				m3 = max(m3, math.Float32bits(v[i+24])&0x7fffffff)
			}
			mag = max(m0, m1, m2, m3)
		}
		if mag >= 0x7f800000 {
			binary.LittleEndian.PutUint16(b, 0x7e00)
			clear(b[2:])
			continue
		}
		if mag == 0 {
			if w == 8 {
				clear(b[:34])
			} else {
				// GGML uses a negative zero scale and offset codes of 8.
				binary.LittleEndian.PutUint16(b, 0x8000)
				for i := range b[2:18] {
					b[i+2] = 0x88
				}
			}
			continue
		}
		d := math.Float32frombits(peak) / -8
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
			b = b[:18]
			for i := range 16 {
				// Explicit rounding prevents fusion of the multiply and offset.
				a := min(15, int32(float32(v[i]*inv)+8.5))
				c := min(15, int32(float32(v[i+16]*inv)+8.5))
				b[i+2] = byte(a | c<<4)
			}
		} else {
			b = b[:34]
			// The scale is positive, so the input supplies the sign.
			// Bias by the predecessor of 0.5 as in the SIMD kernel.
			// Round the product separately before applying the bias.
			code := func(x float32) byte {
				bias := math.Float32frombits(math.Float32bits(x)&0x80000000 | 0x3effffff)
				return byte(int8(float32(x*inv) + bias))
			}
			for i := range 16 {
				b[2+i] = code(v[i])
				b[18+i] = code(v[16+i])
			}
		}
	}
}

func Decode(dst []float32, src []byte, w int) {
	for len(dst) > 0 {
		s := ReadScale(src)
		block := dst[:32]
		if w == 4 {
			for i, c := range src[2:18] {
				block[i] = float32(int32(c&15)-8) * s
				block[16+i] = float32(int32(c>>4)-8) * s
			}
		} else {
			codes := src[2:34]
			for i := range 16 {
				block[i] = float32(int8(codes[i])) * s
				block[16+i] = float32(int8(codes[16+i])) * s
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
