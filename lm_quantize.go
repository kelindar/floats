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
	bits := math.Float32bits(peak)
	for i := n; i < len(src); i++ {
		v := float64(src[i])
		sums[i&7] += v * v
		bits = max(bits, math.Float32bits(src[i])&0x7fffffff)
	}
	return math.Float32frombits(bits)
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
	if x.w == 4 {
		return lmCode(v, lmBins4[:], 4, 15)
	}
	return lmCode(v, lmBins8[:], 64, 255)
}

func lmCode(v float32, bins []uint32, step float32, mask byte) byte {
	// Negative values and both zeros select the reflected half of the
	// table. Positive values use their predecessor for lower-index ties.
	raw := math.Float32bits(v)
	negative := (raw | (raw - 1)) >> 31
	bits := raw&0x7fffffff - (1 - negative)
	entry := bins[min(int(math.Float32frombits(bits)*step), len(bins)-1)]

	// The low 24 bits store the cut. A borrow decrements the index.
	borrow := (bits&0xffffff - entry&0xffffff) >> 31
	return byte((entry>>24)-borrow) ^ (byte(-negative) & mask)
}

func (x lm) pack(src []float32, s float32) {
	i := lmEncodeVector(x.data, src, s, x.w)
	if x.w == 4 {
		for ; i+1 < len(src); i += 2 {
			lo := lmCode(src[i]/s, lmBins4[:], 4, 15)
			hi := lmCode(src[i+1]/s, lmBins4[:], 4, 15)
			x.data[i/2] = lo | hi<<4
		}
		if i < len(src) {
			x.data[i/2] = x.code(src[i] / s)
		}
	} else {
		for ; i < len(src); i++ {
			x.data[i] = lmCode(src[i]/s, lmBins8[:], 64, 255)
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
	i := lmDecodeVector(dst, x.data, x.book(), s, x.w)
	if x.w == 4 {
		for ; i+1 < x.n; i += 2 {
			v := x.data[i/2]
			dst[i] = lmBook4[v&15] * s
			dst[i+1] = lmBook4[v>>4] * s
		}
		if i < x.n {
			dst[i] = lmBook4[x.data[i/2]&15] * s
		}
	} else {
		for ; i < x.n; i++ {
			dst[i] = lmBook8[x.data[i]] * s
		}
	}
}
