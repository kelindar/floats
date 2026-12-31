// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

package floats

import "iter"

// Vector constrains generic algorithms to the supported storage formats.
// Bytes and All expose the underlying storage. Keep it valid while using
// the view or iterator. Computations do not retain input or output slices.
type Vector interface {
	formats
	Len() int
	Bytes() []byte
	At(int) float32
	All() iter.Seq2[int, float32]
	Encode([]float32)
	Decode([]float32)
	Norm() float32
	Sum() float32
	MinMax() (float32, float32)
	Normalize([]float32)
	Scale(float32)
	Axpy([]float32, float32)

	dot32([]float32) float32
	dotNorm32([]float32) (dot, norm2 float32)
	cosine32([]float32) float32
}

// DotBatch writes rows[i].Dot(query) to dst[i]. It checks every row
// before writing. dst must have room for all rows and must not overlap
// query or row storage. No buffers are retained.
func DotBatch[V Vector](dst []float32, rows []V, query []float32) {
	checkBatch(dst, rows, query)
	start := batchVector(dst, rows, query)
	for i := start; i < len(rows); i++ {
		dst[i] = rows[i].dot32(query)
	}
}

func checkBatch[V Vector](dst []float32, rows []V, query []float32) {
	if len(dst) < len(rows) {
		panic("floats: short destination")
	}
	if len(rows) == 0 {
		return
	}
	// Compute the expected block storage once for the entire batch.
	switch r := any(rows).(type) {
	case []Q4:
		checkQRows(r, SizeQ4(len(query)))
	case []Q8:
		checkQRows(r, SizeQ8(len(query)))
	default:
		for _, row := range rows {
			if row.Len() != len(query) {
				panic("floats: unequal lengths")
			}
		}
	}
}

func checkQRows[V Q4 | Q8](rows []V, want int) {
	for i := range rows {
		if len(qBlocks(rows[i]).data) != want {
			panic("floats: unequal lengths")
		}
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
		copy(dst.Bytes(), same.Bytes())
		return
	}

	if v, ok := any(dst).(FP32); ok {
		src.Decode(v)
		return
	}
	if v, ok := any(src).(FP32); ok {
		dst.Encode(v)
		return
	}
	convertRemainder(dst, src, convertVector(dst, src, n), n)
}

func decodeChunk(src any, chunk []float32, i, end int) {
	switch x := src.(type) {
	case FP4:
		x.Slice(i, end).Decode(chunk)
	case FP8:
		x[i:end].Decode(chunk)
	case FP16:
		x[i:end].Decode(chunk)
	case Q4:
		x.Slice(i, end).Decode(chunk)
	case Q8:
		x.Slice(i, end).Decode(chunk)
	}
}

func convertRemainder(dst, src any, start, n int) {
	// Keep scratch on the stack. Calling Encode or Decode through a
	// generic method dictionary would make the scratch slice escape.
	// Amortize dispatch across eight complete GGML blocks.
	var buf [8 * QBlockSize]float32
	for i := start; i < n; i += len(buf) {
		end := min(n, i+len(buf))
		chunk := buf[:end-i]
		decodeChunk(src, chunk, i, end)
		switch x := dst.(type) {
		case FP4:
			x.Slice(i, end).Encode(chunk)
		case FP8:
			x[i:end].Encode(chunk)
		case FP16:
			x[i:end].Encode(chunk)
		case Q4:
			x.Slice(i, end).Encode(chunk)
		case Q8:
			x.Slice(i, end).Encode(chunk)
		}
	}
}

// Axpy adds alpha*x to an equal-length, disjoint float32 destination.
// It leaves x unchanged and does not retain dst.
func (x FP4) Axpy(dst []float32, alpha float32) {
	if len(dst) != x.n {
		panic("floats: unequal lengths")
	}
	for i := axpyVector(dst, x.data, 4, alpha); i < x.n; i++ {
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
	for i := axpyVector(dst, rawBytes(x), width[T](), alpha); i < len(x); i++ {
		dst[i] += float32(alpha * widen(x[i]))
	}
}
