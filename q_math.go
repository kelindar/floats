package floats

import (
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
)

func (x qBlocks) reduce(y []byte, q []float32, w, op int) (float64, float64, float64) {
	if op <= qCosine32 {
		if len(q) != len(x.data)/(2+w*4)*32 {
			panic("floats: unequal lengths")
		}
	} else if op != qNorm && len(y) != len(x.data) {
		panic("floats: unequal lengths")
	}
	if len(x.data) == 0 {
		return 0, 0, 0
	}
	return qReduceVector(x.data, y, q, w, op)
}

// Binary16 times an eight-bit integer is exactly representable in
// float32. Accumulate in double, including for extreme float32 queries.
func qReduce(x, y []byte, q []float32, w, op int) (xy, xx, yy float64) {
	stride := 2 + w*4
	for j := 0; j < len(x); j += stride {
		b := x[j : j+stride]
		s := float64(qScale(b))
		if op <= qCosine32 {
			var d, n float64
			for i, v := range q[:32] {
				a, r := float64(qCode(b, i, w)), float64(v)
				if math.IsInf(s, 0) {
					a *= s
				}
				d += a * r
				if op != qDot32 {
					n += a * a
				}
				if op == qCosine32 {
					yy += r * r
				}
			}
			if math.IsInf(s, 0) {
				s = 1
			}
			xy += s * d
			xx += s * s * n
			q = q[32:]
			continue
		}
		var c []byte
		var t float64
		if op != qNorm {
			c = y[j : j+stride]
			t = float64(qScale(c))
		}
		for i := range QBlockSize {
			a := float64(qCode(b, i, w)) * s
			if op == qNorm {
				xx += a * a
				continue
			}
			r := float64(qCode(c, i, w)) * t
			if op == qDistance {
				d := a - r
				xy += d * d
				continue
			}
			xy += a * r
			if op == qCosine {
				xx += a * a
				yy += r * r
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
	n := len(x.data) / (2 + 4*w) * 32
	if len(dst) < n {
		panic("floats: short destination")
	}
	length := x.norm(w)
	if length == 0 {
		clear(dst[:n])
		return
	}
	x.decode(dst, w)
	inv := 1 / length
	for i, v := range dst[:n] {
		dst[i] = float32(float64(v) * inv)
	}
}

func (x qBlocks) scale(factor float32, w int) {
	for b := x.data; len(b) > 0; b = b[2+4*w:] {
		binary.LittleEndian.PutUint16(b, New16(qScale(b)*factor).Bits())
	}
}

func (x qBlocks) equal(y []byte, w int) bool {
	if len(x.data) != len(y) {
		return false
	}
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

func (x qBlocks) sum(w int) float32 {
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
	lo, hi := float32(math.Inf(1)), float32(math.Inf(-1))
	for _, v := range x.all(w) {
		lo = min(lo, v)
		hi = max(hi, v)
	}
	return lo, hi
}

func (x qBlocks) axpy(dst []float32, alpha float32, w int) {
	if len(dst) != len(x.data)/(2+w*4)*32 {
		panic("floats: unequal lengths")
	}
	for i, v := range x.all(w) {
		dst[i] += float32(alpha * v)
	}
}
