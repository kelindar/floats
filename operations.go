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

func copyVector[V Vector](dst, src V) {
	switch x := any(dst).(type) {
	case FP4:
		copy(x.data, any(src).(FP4).data)
	case FP8:
		copy(x, any(src).(FP8))
	case FP16:
		copy(x, any(src).(FP16))
	case MXFP4:
		y := any(src).(MXFP4)
		copy(x.Data, y.Data)
		copy(x.Scales, y.Scales)
	case MXFP8:
		y := any(src).(MXFP8)
		copy(x.Data, y.Data)
		copy(x.Scales, y.Scales)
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
func (x FP8) Axpy(dst []float32, alpha float32) {
	if len(dst) != len(x) {
		panic("floats: unequal lengths")
	}
	for i := axpyVector(dst, x.Bytes(), nil, 8, alpha); i < len(x); i++ {
		dst[i] += float32(alpha * x[i].Float32())
	}
}

// Axpy adds alpha*x to an equal-length, disjoint float32 destination.
func (x FP16) Axpy(dst []float32, alpha float32) {
	if len(dst) != len(x) {
		panic("floats: unequal lengths")
	}
	for i := axpyVector(dst, x.Bytes(), nil, 16, alpha); i < len(x); i++ {
		dst[i] += float32(alpha * x[i].Float32())
	}
}
