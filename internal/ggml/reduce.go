// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

package ggml

import (
	"encoding/binary"
	"math"
)

// Operation numbers match the gocc reductions.
const (
	Dot32 = iota
	DotNorm
	Cosine32
	Dot
	Cosine
	Norm
	Distance
	Cross // Q4 on the left, Q8 on the right
	CrossDot
	BatchDotNorm // Portable only. CosineBatch has verified that the query is finite.
)

// Binary16 times an eight-bit integer is exactly representable in
// float32. Accumulate in double, including for extreme float32 queries.
func Reduce(x, y []byte, q []float32, w, op int) (xy, xx, yy float64) {
	batch := op == BatchDotNorm
	if batch {
		op = DotNorm
	}
	stride := 2 + w*4
	for j := 0; j < len(x); j += stride {
		b := x[j : j+stride]
		if batch && binary.LittleEndian.Uint16(b)&0x7fff == 0 {
			q = q[32:]
			continue
		}
		s := float64(ReadScale(b))
		if op == DotNorm && !math.IsInf(s, 0) {
			// For finite scales, accumulate exact code squares without
			// testing the operation or scaling individual query terms.
			var d float64
			var squares int
			query := q[:32]
			add := func(code int, v float32) {
				d += float64(code) * float64(v)
				squares += code * code
			}
			if w == 4 {
				for i, c := range b[2:18] {
					add(int(c&15)-8, query[i])
				}
				for i, c := range b[2:18] {
					add(int(c>>4)-8, query[16+i])
				}
			} else {
				for i, c := range b[2:34] {
					add(int(int8(c)), query[i])
				}
			}
			xy += s * d
			xx += s * s * float64(squares)
			q = q[32:]
			continue
		}
		if op <= Cosine32 {
			var d, n float64
			// Fold finite scales into the block result. Infinite scales
			// must multiply each code so zero times infinity stays NaN.
			mult := 1.0
			if math.IsInf(s, 0) {
				mult, s = s, 1
			}
			add := func(code int, v float32) {
				a, r := float64(code)*mult, float64(v)
				d += a * r
				if op != Dot32 {
					n += a * a
				}
				if op == Cosine32 {
					yy += r * r
				}
			}
			query := q[:32]
			if w == 4 {
				// Keep the original summation order across the split halves.
				for i, c := range b[2:18] {
					add(int(c&15)-8, query[i])
				}
				for i, c := range b[2:18] {
					add(int(c>>4)-8, query[16+i])
				}
			} else {
				for i, c := range b[2:34] {
					add(int(int8(c)), query[i])
				}
			}
			xy += s * d
			xx += s * s * n
			q = q[32:]
			continue
		}
		if op == Norm {
			square := func(code int) {
				a := float64(code) * s
				xx += a * a
			}
			if w == 4 {
				for _, v := range b[2:18] {
					square(int(v&15) - 8)
				}
				for _, v := range b[2:18] {
					square(int(v>>4) - 8)
				}
			} else {
				for _, v := range b[2:34] {
					square(int(int8(v)))
				}
			}
			continue
		}
		if op >= Cross {
			c := y[:34]
			t := float64(ReadScale(c))
			for i, v := range c[2:] {
				a, r := float64(Code4(b, i))*s, float64(int8(v))*t
				xy += a * r
				xx += a * a
				yy += r * r
			}
			y = y[34:]
			continue
		}
		c := y[j : j+stride]
		t := float64(ReadScale(c))
		add := func(u, v int) {
			a, r := float64(u)*s, float64(v)*t
			if op == Distance {
				d := a - r
				xy += d * d
				return
			}
			xy += a * r
			if op == Cosine {
				xx += a * a
				yy += r * r
			}
		}
		if w == 4 {
			p, r := b[2:18], c[2:18]
			for i, v := range p {
				add(int(v&15)-8, int(r[i]&15)-8)
			}
			for i, v := range p {
				add(int(v>>4)-8, int(r[i]>>4)-8)
			}
		} else {
			p, r := b[2:34], c[2:34]
			for i, v := range p {
				add(int(int8(v)), int(int8(r[i])))
			}
		}
	}
	return
}
