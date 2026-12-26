package floats

import "math"

// Operation numbers match csrc/lmsearch.h.
const (
	lmDot32 = iota
	lmDotNorm32
	lmCosine32
	lmDot
	lmCosine
	lmNorm
	lmDistance
)

// The innermost LMFP8 centroid is just over 2^-7. Below this
// scale, decoding may round some values to subnormals or zero.
func (x lm) tiny() bool {
	bits := x.bits() & 0x7fffffff
	return bits-1 < math.Float32bits(0x1p-119)-1
}

// Accumulate in codebook units. Distance instead subtracts decoded
// float32 values directly to avoid cancellation between nearly equal rows.
func (x lm) reduce(y lm, q []float32, op int) (float64, float64, float64) {
	if op <= lmCosine32 {
		if x.n != len(q) {
			panic("floats: unequal lengths")
		}
	} else if op != lmNorm && x.n != y.n {
		panic("floats: unequal lengths")
	}
	var sums [3]float64
	c := x.book()
	sx, sy := x.scale(), y.scale()
	tinyX, tinyY := x.tiny(), y.tiny()
	i := 0
	if !tinyX && !tinyY {
		if op == lmDistance {
			sums[1], sums[2] = float64(sx), float64(sy)
		}
		i = lmSearchVector(&sums, x.data, y.data, q, c, x.n, x.w, op)
	}
	xy, xx, yy := sums[0], sums[1], sums[2]
	if i == x.n {
		return xy, xx, yy
	}
	// The portable mixed path can read two query values per packed byte.
	if op == lmDot32 && !tinyX {
		if x.w == 4 {
			for ; i+1 < x.n; i += 2 {
				v := x.data[i/2]
				xy += float64(lmBook4[v&15]) * float64(q[i])
				xy += float64(lmBook4[v>>4]) * float64(q[i+1])
			}
		} else {
			for ; i < x.n; i++ {
				xy += float64(lmBook8[x.data[i]]) * float64(q[i])
			}
		}
	}
	for ; i < x.n; i++ {
		a := float64(c[x.index(i)])
		if tinyX {
			a = float64(float32(a)*sx) / float64(sx)
		}
		if op == lmNorm {
			xx += a * a
			continue
		}
		var b float64
		if op <= lmCosine32 {
			b = float64(q[i])
		} else {
			b = float64(c[y.index(i)])
			if tinyY {
				b = float64(float32(b)*sy) / float64(sy)
			}
		}
		if op == lmDistance {
			d := float64(float32(a)*sx) - float64(float32(b)*sy)
			xy += d * d
			continue
		}
		xy += a * b
		if op != lmDot && op != lmDot32 {
			xx += a * a
			if op != lmDotNorm32 {
				yy += b * b
			}
		}
	}
	return xy, xx, yy
}

// Dot32 returns the inner product with an equal-length float32 query.
func (x lm) Dot32(q []float32) float32 {
	xy, _, _ := x.reduce(lm{}, q, lmDot32)
	return float32(xy * float64(x.scale()))
}

// DotNorm32 returns x·q and x·x in one pass.
func (x lm) DotNorm32(q []float32) (dot, norm2 float32) {
	xy, xx, _ := x.reduce(lm{}, q, lmDotNorm32)
	s := float64(x.scale())
	return float32(xy * s), float32(xx * s * s)
}

// Cosine32 returns cosine similarity, or NaN for a zero norm.
func (x lm) Cosine32(q []float32) float32 {
	xy, xx, yy := x.reduce(lm{}, q, lmCosine32)
	return lmSimilarity(xy, xx, yy, float64(x.scale()))
}

// Cancel the magnitude of the scale without losing its sign.
func lmSimilarity(xy, xx, yy, s float64) float32 {
	if s == 0 || math.IsInf(s, 0) || math.IsNaN(s) {
		return float32(math.NaN())
	}
	return similarity(xy*math.Copysign(1, s), xx, yy)
}

// Dot returns the inner product with an equal-length vector.
func (x LMFP4) Dot(y LMFP4) float32 { return x.dot(y.lm) }

// Dot returns the inner product with an equal-length vector.
func (x LMFP8) Dot(y LMFP8) float32 { return x.dot(y.lm) }

func (x lm) dot(y lm) float32 {
	xy, _, _ := x.reduce(y, nil, lmDot)
	return float32(xy * float64(x.scale()) * float64(y.scale()))
}

// Cosine returns cosine similarity, or NaN for a zero norm.
func (x LMFP4) Cosine(y LMFP4) float32 { return x.cosine(y.lm) }

// Cosine returns cosine similarity, or NaN for a zero norm.
func (x LMFP8) Cosine(y LMFP8) float32 { return x.cosine(y.lm) }

func (x lm) cosine(y lm) float32 {
	xy, xx, yy := x.reduce(y, nil, lmCosine)
	return lmSimilarity(xy, xx, yy, float64(x.scale())*float64(y.scale()))
}

// DistanceSquared returns the sum of squared differences.
func (x LMFP4) DistanceSquared(y LMFP4) float32 { return x.distance(y.lm) }

// DistanceSquared returns the sum of squared differences.
func (x LMFP8) DistanceSquared(y LMFP8) float32 { return x.distance(y.lm) }

func (x lm) distance(y lm) float32 {
	d, _, _ := x.reduce(y, nil, lmDistance)
	return float32(d)
}

// Norm returns the Euclidean length.
func (x lm) Norm() float32 {
	_, xx, _ := x.reduce(lm{}, nil, lmNorm)
	return float32(math.Sqrt(xx) * math.Abs(float64(x.scale())))
}

// Normalize writes a unit vector to dst, or zeros for a zero vector.
func (x lm) Normalize(dst []float32) {
	if len(dst) < x.n {
		panic("floats: short destination")
	}
	s := float64(x.scale())
	_, xx, _ := x.reduce(lm{}, nil, lmNorm)
	if s == 0 || xx == 0 {
		clear(dst[:x.n])
		return
	}
	if x.tiny() {
		norm := math.Abs(s) * math.Sqrt(xx)
		for i := range x.n {
			dst[i] = float32(float64(x.At(i)) / norm)
		}
		return
	}
	x.expand(dst[:x.n], float32(s/(math.Abs(s)*math.Sqrt(xx))))
}

// Sum returns the sum of decoded values.
func (x lm) Sum() float32 {
	c, s := x.book(), x.scale()
	var sum float64
	for i := range x.n {
		sum += float64(c[x.index(i)] * s)
	}
	return float32(sum)
}

// MinMax returns both extrema, or two NaNs for a NaN vector.
// An empty vector panics.
func (x lm) MinMax() (float32, float32) {
	if x.n == 0 {
		panic("floats: empty input")
	}
	lo, hi := x.At(0), x.At(0)
	c, s := x.book(), x.scale()
	for i := 1; i < x.n; i++ {
		v := c[x.index(i)] * s
		lo, hi = min(lo, v), max(hi, v)
	}
	return lo, hi
}

// Axpy adds alpha*x to an equal-length disjoint float32 destination.
func (x lm) Axpy(dst []float32, alpha float32) {
	if len(dst) != x.n {
		panic("floats: unequal lengths")
	}
	c, s := x.book(), x.scale()
	for i := range dst {
		dst[i] += float32(alpha * (c[x.index(i)] * s))
	}
}
