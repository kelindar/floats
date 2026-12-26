// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

package floats

import (
	"bytes"
	"encoding/binary"
	"math"
)

// Operation numbers match the gocc reductions.
const (
	qDot32 = iota
	qDotNorm32
	qCosine32
	qDot
	qCosine
	qNorm
	qDistance
	qCross // Q4 on the left, Q8 on the right
	qCrossDot
)

func (x qBlocks) checkReduction(y []byte, q []float32, w, op int) int {
	n := x.blocks(w)
	if op <= qCosine32 {
		if len(q) != n*QBlockSize {
			panic("floats: unequal lengths")
		}
	} else if op >= qCross {
		if n != len(y)/34 {
			panic("floats: unequal lengths")
		}
	} else if op != qNorm && len(y) != len(x.data) {
		panic("floats: unequal lengths")
	}
	return n
}

// Binary16 times an eight-bit integer is exactly representable in
// float32. Accumulate in double, including for extreme float32 queries.
func qReduce(x, y []byte, q []float32, w, op int) (xy, xx, yy float64) {
	stride := 2 + w*4
	for j := 0; j < len(x); j += stride {
		b := x[j : j+stride]
		s := float64(qScale(b))
		if op == qDotNorm32 && !math.IsInf(s, 0) {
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
		if op <= qCosine32 {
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
				if op != qDot32 {
					n += a * a
				}
				if op == qCosine32 {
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
		if op == qNorm {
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
		if op >= qCross {
			c := y[:34]
			t := float64(qScale(c))
			for i, v := range c[2:] {
				a, r := float64(q4Code(b, i))*s, float64(int8(v))*t
				xy += a * r
				xx += a * a
				yy += r * r
			}
			y = y[34:]
			continue
		}
		c := y[j : j+stride]
		t := float64(qScale(c))
		add := func(u, v int) {
			a, r := float64(u)*s, float64(v)*t
			if op == qDistance {
				d := a - r
				xy += d * d
				return
			}
			xy += a * r
			if op == qCosine {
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

func (x qBlocks) norm(w int) float64 {
	_, n, _ := x.reduce(nil, nil, w, qNorm)
	return math.Sqrt(n)
}

func (x qBlocks) normalize(dst []float32, w int) {
	n := x.blocks(w) * QBlockSize
	if len(dst) < n {
		panic("floats: short destination")
	}
	length := x.norm(w)
	if length == 0 {
		clear(dst[:n])
		return
	}
	x.normalizeInto(dst[:n], 1/length, w)
}

func (x qBlocks) normalizeGo(dst []float32, inv float64, w int) {
	x.decode(dst, w)
	for i, v := range dst {
		dst[i] = float32(float64(v) * inv)
	}
}

func (x qBlocks) scaleGo(factor float32, w int) {
	for b := x.data; len(b) > 0; b = b[2+4*w:] {
		binary.LittleEndian.PutUint16(b, New16(qScale(b)*factor).Bits())
	}
}

func (x qBlocks) equal(y []byte, w int) bool {
	if len(x.data) != len(y) {
		return false
	}

	// Matching payloads with finite scales are equal. Nonfinite scales
	// still need numeric comparison because Inf times zero is NaN.
	if bytes.Equal(x.data, y) {
		for b := x.data; len(b) > 0; b = b[2+4*w:] {
			if b[1]&0x7c == 0x7c {
				return x.equalGo(y, w)
			}
		}
		return true
	}
	return x.equalGo(y, w)
}

func (x qBlocks) equalGo(y []byte, w int) bool {
	for a := x.data; len(a) > 0; a = a[2+4*w:] {
		s, t := qScale(a), qScale(y)
		for i := range QBlockSize {
			if s*float32(qCode(a, i, w)) != t*float32(qCode(y, i, w)) {
				return false
			}
		}
		y = y[2+4*w:]
	}
	return true
}

func (x qBlocks) sumGo(w int) float32 {
	var sum float64
	for b := x.data; len(b) > 0; b = b[2+4*w:] {
		s := float64(qScale(b))
		for i := range QBlockSize {
			sum += s * float64(qCode(b, i, w))
		}
	}
	return float32(sum)
}

func (x qBlocks) minMax(w int) (float32, float32) {
	if len(x.data) == 0 {
		panic("floats: empty input")
	}
	return x.extrema(w)
}

func (x qBlocks) extremaGo(w int) (float32, float32) {
	lo, hi := float32(math.Inf(1)), float32(math.Inf(-1))
	for _, v := range x.all(w) {
		lo = min(lo, v)
		hi = max(hi, v)
	}
	return lo, hi
}

func (x qBlocks) axpy(dst []float32, alpha float32, w int) {
	if len(dst) != x.blocks(w)*QBlockSize {
		panic("floats: unequal lengths")
	}
	x.axpyInto(dst, alpha, w)
}

func (x qBlocks) axpyGo(dst []float32, alpha float32, w int) {
	for i, v := range x.all(w) {
		dst[i] += float32(alpha * v)
	}
}
