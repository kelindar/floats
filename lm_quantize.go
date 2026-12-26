package floats

import "math"

// Encode replaces a whole vector from exactly Len values. Nonfinite
// input marks the entire vector NaN. Partial slices cannot be re-encoded.
func (x lm) Encode(src []float32) {
	if len(src) != x.n {
		panic("floats: unequal lengths")
	}
	x.writable()
	var sums [8]float64
	peak := lmStats(src, &sums)
	if scale := x.chooseScale(sums, peak); scale > 0 {
		x.pack(src, scale)
	}
}

func lmStats(src []float32, sums *[8]float64) float32 {
	n, peak := lmStatsVector(src, sums)
	for i := n; i < len(src); i++ {
		v := float64(src[i])
		sums[i&7] += v * v
		peak = max(peak, float32(math.Abs(v)))
	}
	return peak
}

// RMS fits the Gaussian tables. A peak guard limits clipping when a
// few large coordinates dominate. Keep even the smallest nonzero scale.
func (x lm) chooseScale(sums [8]float64, peak float32) float32 {
	var total float64
	for _, v := range sums {
		total += v
	}
	if total == 0 || !(total <= math.MaxFloat64) {
		clear(x.data)
		var s float32
		if total != 0 {
			s = float32(math.NaN())
		}
		x.setBits(math.Float32bits(s))
		return 0
	}
	guard := float32(5.5)
	if x.w == 8 {
		guard = 4.6
	}
	s := max(float32(math.Sqrt(total/float64(x.n))), peak/guard, float32(math.SmallestNonzeroFloat32))
	// A finite peak can round to a centroid just beyond float32 range.
	// Keep the chosen indices and lower only the stored multiplier.
	stored := s
	if s > math.MaxFloat32/5 {
		c := x.book()[x.code(peak/s)]
		if math.IsInf(float64(c*s), 1) {
			stored = math.Nextafter32(math.MaxFloat32/c, 0)
		}
	}
	x.setBits(math.Float32bits(stored))
	return s
}

// Decision boundaries are rounded once to float32. Ties select the
// lower index, including both signs of zero.
func (x lm) code(v float32) byte {
	// Reflect negatives around the middle pair. On the positive side
	// use the predecessor to make the same inclusive lookup resolve ties.
	bits := math.Float32bits(v) & 0x7fffffff
	if v > 0 {
		bits--
	}
	a := math.Float32frombits(bits)
	var entry uint32
	if x.w == 4 {
		entry = lmBins4[min(int(a*4), 15)]
	} else {
		entry = lmBins8[min(int(a*64), 319)]
	}
	idx := byte(entry >> 24)
	if bits&0xffffff < entry&0xffffff {
		idx--
	}
	if v <= 0 {
		return idx ^ byte(1<<x.w-1)
	}
	return idx
}

func (x lm) pack(src []float32, s float32) {
	i := lmEncodeVector(x.data, src, s, x.w)
	if x.w == 4 {
		for ; i+1 < len(src); i += 2 {
			x.data[i/2] = x.code(src[i]/s) | x.code(src[i+1]/s)<<4
		}
		if i < len(src) {
			x.data[i/2] = x.code(src[i] / s)
		}
	} else {
		for ; i < len(src); i++ {
			x.data[i] = x.code(src[i] / s)
		}
	}
}

// Decode writes the first Len elements of dst. A short destination panics.
func (x lm) Decode(dst []float32) {
	if len(dst) < x.n {
		panic("floats: short destination")
	}
	x.expand(dst[:x.n], x.scale())
}

func (x lm) expand(dst []float32, s float32) {
	c := x.book()
	for i := lmDecodeVector(dst, x.data, c, s, x.w); i < x.n; i++ {
		dst[i] = c[x.index(i)] * s
	}
}
