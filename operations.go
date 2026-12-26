package floats

// Vector constrains generic algorithms to the five storage formats.
// The methods read or update caller-owned buffers without retaining them.
type Vector interface {
	FP4 | FP8 | FP16 | MXFP4 | MXFP8
	Len() int
	At(int) float32
	Encode([]float32)
	Decode([]float32)
	Dot32([]float32) float32
	DotNorm32([]float32) (dot, norm2 float32)
	Cosine32([]float32) float32
	Axpy([]float32, float32)
}

// DotBatch writes rows[i].Dot32(query) to dst[i]. It checks every row
// before writing. dst must have room for all rows and must not overlap
// query or row storage. No buffers are retained.
func DotBatch[V Vector](dst []float32, rows []V, query []float32) {
	if len(dst) < len(rows) {
		panic("floats: short destination")
	}
	for _, row := range rows {
		if row.Len() != len(query) {
			panic("floats: unequal lengths")
		}
	}
	start := batchVector(dst, rows, query)
	for i := start; i < len(rows); i++ {
		dst[i] = rows[i].Dot32(query)
	}
}

// Convert writes src into an equal-length vector of any format. Matching
// formats copy their bits. Other conversions round through float32 in
// fixed-size chunks. Storage must be disjoint and neither vector is retained.
func Convert[D, S Vector](dst D, src S) {
	n := src.Len()
	if dst.Len() != n {
		panic("floats: unequal lengths")
	}
	if same, ok := any(src).(D); ok {
		copyVector(dst, same)
		return
	}

	convertRemainder(dst, src, convertVector(dst, src, n), n)
}

func convertRemainder(dst, src any, start, n int) {
	// Keep scratch on the stack. Calling Encode or Decode through a
	// generic method dictionary would make the scratch slice escape.
	var buf [MXBlockSize]float32
	for i := start; i < n; i += len(buf) {
		end := min(n, i+len(buf))
		chunk := buf[:end-i]
		switch x := src.(type) {
		case FP4:
			x.Slice(i, end).Decode(chunk)
		case FP8:
			x[i:end].Decode(chunk)
		case FP16:
			x[i:end].Decode(chunk)
		case MXFP4:
			x.Slice(i, end).Decode(chunk)
		case MXFP8:
			x.Slice(i, end).Decode(chunk)
		}
		switch x := dst.(type) {
		case FP4:
			x.Slice(i, end).Encode(chunk)
		case FP8:
			x[i:end].Encode(chunk)
		case FP16:
			x[i:end].Encode(chunk)
		case MXFP4:
			x.Slice(i, end).Encode(chunk)
		case MXFP8:
			x.Slice(i, end).Encode(chunk)
		}
	}
}

// Storage is already validated by Len. Copy raw bytes for identical
// formats to preserve NaN payloads, padding bits and MX scales.
func copyVector[V Vector](dst, src V) {
	d, ds, _ := vectorStorage(dst)
	s, ss, _ := vectorStorage(src)
	copy(d, s)
	copy(ds, ss)
}

func vectorStorage[V Vector](v V) (data []byte, scales []E8M0, width int) {
	switch x := any(v).(type) {
	case FP4:
		return x.data, nil, 4
	case FP8:
		return x.Bytes(), nil, 8
	case FP16:
		return x.Bytes(), nil, 16
	case MXFP4:
		return x.Data, x.Scales, 4
	default:
		y := any(v).(MXFP8)
		return y.Data, y.Scales, 8
	}
}

// Axpy adds alpha*x to an equal-length, disjoint float32 destination.
// It leaves x unchanged and does not retain dst.
func (x FP4) Axpy(dst []float32, alpha float32) { x.compact().axpy(dst, alpha) }

// Axpy adds alpha*x to an equal-length, disjoint float32 destination.
func (x MXFP4) Axpy(dst []float32, alpha float32) { x.compact().axpy(dst, alpha) }

// Axpy adds alpha*x to an equal-length, disjoint float32 destination.
func (x MXFP8) Axpy(dst []float32, alpha float32) { x.compact().axpy(dst, alpha) }

func (x compact) axpy(dst []float32, alpha float32) {
	if len(dst) != x.n {
		panic("floats: unequal lengths")
	}
	for i := axpyVector(dst, x.data, x.scales, x.width, alpha); i < x.n; i++ {
		dst[i] += float32(alpha * x.at(i))
	}
}

// Axpy adds alpha*x to an equal-length, disjoint float32 destination.
func (x FP8) Axpy(dst []float32, alpha float32) { axpy(dst, x, alpha) }

// Axpy adds alpha*x to an equal-length, disjoint float32 destination.
func (x FP16) Axpy(dst []float32, alpha float32) { axpy(dst, x, alpha) }

func axpy[T scalar](dst []float32, x []T, alpha float32) {
	if len(dst) != len(x) {
		panic("floats: unequal lengths")
	}
	for i := axpyVector(dst, rawBytes(x), nil, width[T](), alpha); i < len(x); i++ {
		dst[i] += float32(alpha * widen(x[i]))
	}
}
