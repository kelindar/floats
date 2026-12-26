//go:build !baseline && !prelm

package main

import (
	"github.com/kelindar/bench"
	"github.com/kelindar/floats"
)

// Each LM row needs its own scale even when all rows share an arena.
func lmCases(b *bench.B, scan bool, n int) []measurement {
	a := run(b, scan, n, "LMFP4", func(n int) floats.LMFP4 { return floats.NewLMFP4(n) }, floats.SizeLMFP4(n), func(n int, buf []byte) floats.LMFP4 { return floats.NewLMFP4(n, buf) })
	return append(a, run(b, scan, n, "LMFP8", func(n int) floats.LMFP8 { return floats.NewLMFP8(n) }, floats.SizeLMFP8(n), func(n int, buf []byte) floats.LMFP8 { return floats.NewLMFP8(n, buf) })...)
}
func batch[V vector[V]](dst []float32, rows []V, q []float32) { floats.DotBatch(dst, rows, q) }
