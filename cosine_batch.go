// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

package floats

import (
	"math"

	"github.com/kelindar/floats/internal/ggml"
)

// CosineBatch writes rows[i].Cosine(query) to dst[i], sharing the query
// norm across rows. A zero norm gives NaN. It checks every length before
// writing. dst must have room for all scores and must not overlap the query
// or row storage. No buffers are retained.
func CosineBatch[V Vector](dst []float32, rows []V, query []float32) {
	checkBatch(dst, rows, query)
	if len(rows) == 0 {
		return
	}
	// Fuse query statistics into the first row, even for a one-row
	// batch. Keep the wide intermediates used by Cosine throughout.
	var dot, xx, norm float64
	switch r := any(rows).(type) {
	case []Q4:
		dot, xx, norm = qBlocks(r[0]).reduce(nil, query, 4, ggml.Cosine32)
	case []Q8:
		dot, xx, norm = qBlocks(r[0]).reduce(nil, query, 8, ggml.Cosine32)
	case []FP4:
		dot, xx, norm = searchPacked(r[0].data, r[0].n, query, true)
	case []FP8:
		dot, xx, norm = searchFlat([]Float8(r[0]), query, true)
	case []FP32:
		dot, xx, norm = r[0].reduce(query, singleCosine)
	case []FP16:
		dot, xx, norm = searchFlat([]Float16(r[0]), query, true)
	}
	if norm == 0 || math.IsNaN(norm) || math.IsInf(norm, 1) {
		for i := range rows {
			dst[i] = float32(math.NaN())
		}
		return
	}
	dst[0] = similarity(dot, xx, norm)
	if len(rows) == 1 {
		return
	}
	dst, rows = dst[1:], rows[1:]
	inv := 1 / math.Sqrt(norm)
	switch r := any(rows).(type) {
	case []Q4:
		cosineQ(dst, r, query, 4, inv)
	case []Q8:
		cosineQ(dst, r, query, 8, inv)
	case []FP4:
		for i, x := range r {
			dot, xx, _ := searchPacked(x.data, x.n, query, false)
			dst[i] = cosineScore(dot, xx, inv)
		}
	case []FP8:
		cosineFlat(dst, r, query, inv)
	case []FP32:
		for i, x := range r {
			dot, xx, _ := x.reduce(query, singleDotNorm)
			dst[i] = cosineScore(dot, xx, inv)
		}
	case []FP16:
		cosineHalf(dst, r, query, inv)
	}
}

func cosineFlat[T scalar, V ~[]T](dst []float32, rows []V, q []float32, inv float64) {
	for i, x := range rows {
		dot, xx, _ := searchFlat([]T(x), q, false)
		dst[i] = cosineScore(dot, xx, inv)
	}
}

func cosineQ[V Q4 | Q8](dst []float32, rows []V, q []float32, w int, inv float64) {
	start := qBatchVector(dst, rows, q, w, inv)
	for i := start; i < len(rows); i++ {
		dot, xx, _ := ggml.Reduce(qBlocks(rows[i]).data, nil, q, w, ggml.BatchDotNorm)
		dst[i] = cosineScore(dot, xx, inv)
	}
}

func cosineScore(dot, xx, inv float64) float32 {
	return float32(min(1.0, max(-1.0, dot*inv/math.Sqrt(xx))))
}
