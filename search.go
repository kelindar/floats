package floats

// The SIMD prefix and scalar tail both return wide sums so Cosine32
// can use lengths outside the float32 range.
func searchFlat[T scalar](x []T, y []float32, cosine bool) (float64, float64, float64) {
	if len(x) != len(y) {
		panic("floats: unequal lengths")
	}
	n, dot, norm, query := searchVector(rawBytes(x), nil, y, width[T](), cosine)

	for i := n; i < len(x); i++ {
		a, b := float64(widen(x[i])), float64(y[i])
		dot += a * b
		norm += a * a
		if cosine {
			query += b * b
		}
	}
	return dot, norm, query
}

func searchPacked(data []byte, scales []E8M0, size, w int, y []float32, cosine bool) (float64, float64, float64) {
	if size != len(y) {
		panic("floats: unequal lengths")
	}
	n, dot, norm, query := searchVector(data, scales, y, w, cosine)
	// Only unscaled FP4 has a partial block. Apply the two MX scale
	// factors after accumulating the block to avoid float32 overflow.
	for ; n < size; n += MXBlockSize {
		var xy, xx, yy float64
		q := y[n:min(n+MXBlockSize, size)]
		if w == 4 {
			for i, v := range data[n/2:][:len(q)/2] {
				a, b := float64(table4[v&15]), float64(table4[v>>4])
				p, r := float64(q[i*2]), float64(q[i*2+1])
				xy += a * p
				xy += b * r
				xx += a*a + b*b
				if cosine {
					yy += p*p + r*r
				}
			}
			if len(q)%2 != 0 {
				a, b := float64(nibble(data, size-1)), float64(q[len(q)-1])
				xy += a * b
				xx += a * a
				if cosine {
					yy += b * b
				}
			}
		} else {
			for i, v := range data[n:][:MXBlockSize] {
				a, b := float64(table8[v]), float64(q[i])
				xy += a * b
				xx += a * a
				if cosine {
					yy += b * b
				}
			}
		}
		if scales != nil {
			scale := float64(scales[n/MXBlockSize].Float32())
			xy *= scale
			xx *= scale * scale
		}
		dot += xy
		norm += xx
		query += yy
	}
	return dot, norm, query
}

// DotNorm32 returns x·y and x·x in one pass. Unequal lengths panic.
func (x FP4) DotNorm32(y []float32) (dot, norm2 float32) {
	xy, xx, _ := searchPacked(x.data, nil, x.n, 4, y, false)
	return float32(xy), float32(xx)
}

// Cosine32 returns cosine similarity with y, or NaN for a zero norm.
// Unequal lengths panic.
func (x FP4) Cosine32(y []float32) float32 {
	return similarity(searchPacked(x.data, nil, x.n, 4, y, true))
}

// DotNorm32 returns x·y and x·x in one pass. Unequal lengths panic.
func (x FP8) DotNorm32(y []float32) (dot, norm2 float32) {
	xy, xx, _ := searchFlat(x, y, false)
	return float32(xy), float32(xx)
}

// Cosine32 returns cosine similarity with y, or NaN for a zero norm.
// Unequal lengths panic.
func (x FP8) Cosine32(y []float32) float32 {
	return similarity(searchFlat(x, y, true))
}

// DotNorm32 returns x·y and x·x in one pass. Unequal lengths panic.
func (x FP16) DotNorm32(y []float32) (dot, norm2 float32) {
	xy, xx, _ := searchFlat(x, y, false)
	return float32(xy), float32(xx)
}

// Cosine32 returns cosine similarity with y, or NaN for a zero norm.
// Unequal lengths panic.
func (x FP16) Cosine32(y []float32) float32 {
	return similarity(searchFlat(x, y, true))
}

// DotNorm32 returns x·y and x·x in one pass. Unequal lengths panic.
func (x MXFP4) DotNorm32(y []float32) (dot, norm2 float32) {
	xy, xx, _ := searchPacked(x.Data, x.Scales, x.Len(), 4, y, false)
	return float32(xy), float32(xx)
}

// Cosine32 returns cosine similarity with y, or NaN for a zero norm.
// Unequal lengths panic.
func (x MXFP4) Cosine32(y []float32) float32 {
	return similarity(searchPacked(x.Data, x.Scales, x.Len(), 4, y, true))
}

// DotNorm32 returns x·y and x·x in one pass. Unequal lengths panic.
func (x MXFP8) DotNorm32(y []float32) (dot, norm2 float32) {
	xy, xx, _ := searchPacked(x.Data, x.Scales, x.Len(), 8, y, false)
	return float32(xy), float32(xx)
}

// Cosine32 returns cosine similarity with y, or NaN for a zero norm.
// Unequal lengths panic.
func (x MXFP8) Cosine32(y []float32) float32 {
	return similarity(searchPacked(x.Data, x.Scales, x.Len(), 8, y, true))
}
