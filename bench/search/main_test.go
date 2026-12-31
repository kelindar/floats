// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

package main

import (
	"encoding/gob"
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/kelindar/bench"
	"github.com/kelindar/floats"
)

// Fused mixed search reports the squared norm.
func TestSearchScores(t *testing.T) {
	x := floats.NewFP16(384)
	x.Set(0, 3)
	x.Set(1, 4)
	q := make([]float32, x.Len())
	q[1] = 2
	dot, norm2 := x.DotNorm(q)
	if dot != 8 || norm2 != 25 || x.Cosine(q) != .8 {
		t.Fatalf("dot %g, squared norm %g, cosine %g", dot, norm2, x.Cosine(q))
	}
}

// A scan is one operation. Its time and effective bandwidth use the row count.
func TestReport(t *testing.T) {
	file := filepath.Join(t.TempDir(), "results.gob")
	f, err := os.Create(file)
	if err != nil {
		t.Fatal(err)
	}
	results := map[string]bench.Result{
		"Dot":  {Samples: []float64{90, 20, 10}, Allocs: []float64{0, 0, 0}},
		"Scan": {Samples: []float64{900, 300, 500, 100}, Allocs: []float64{2, 2, 2, 2}},
	}
	if err := gob.NewEncoder(f).Encode(results); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	var out strings.Builder
	if err := report(&out, file, []measurement{{"Dot", 1, 40, 80}, {"Scan", 10, 120, 120}}); err != nil {
		t.Fatal(err)
	}
	const want = "Dot,1,40,80,20.000,50000000,4.000,0,90.000\nScan,10,120,120,40.000,25000000,3.000,2,90.000\n"
	if out.String() != want {
		t.Fatalf("got %q, want %q", out.String(), want)
	}
	if err := report(&out, file, []measurement{{"Missing", 1, 40, 80}}); err == nil {
		t.Fatal("missing benchmark accepted")
	}
}

// BenchmarkScan uses testing.B so benchstat can compare two repository revisions.
func BenchmarkScan(b *testing.B) {
	for _, n := range []int{31, 100, 392, 784, 799} {
		scanCases(b, n, "FP16", floats.NewFP16(n))
		scanCases(b, n, "FP32", floats.NewFP32(n))
	}
	for _, n := range []int{128, 384, 768, 1024, 1536, 3072} {
		scanCases(b, n, "FP16", floats.NewFP16(n))
		scanCases(b, n, "FP32", floats.NewFP32(n))
		scanCases(b, n, "Q8", floats.NewQ8(n))
		scanCases(b, n, "Q4", floats.NewQ4(n))
	}
}

func view[V floats.Vector](n int, p []byte) V {
	var x V
	switch any(x).(type) {
	case floats.FP32:
		return any(floats.NewFP32(n, p)).(V)
	case floats.FP16:
		return any(floats.NewFP16(n, p)).(V)
	case floats.Q8:
		return any(floats.NewQ8(n, p)).(V)
	default:
		return any(floats.NewQ4(n, p)).(V)
	}
}

func scanCases[V floats.Vector](b *testing.B, n int, name string, x V) {
	r := rand.New(rand.NewPCG(42, 57))
	q, src := make([]float32, n), make([]float32, n)
	for i := range q {
		q[i] = float32(r.NormFloat64())
		src[i] = float32(r.NormFloat64())
	}
	x.Encode(src)
	stride := len(x.Bytes())
	report := func(b *testing.B, count int) {
		ns := float64(b.Elapsed().Nanoseconds()) / float64(b.N) / float64(count)
		b.ReportMetric(ns, "ns/vector")
		b.ReportMetric(ns/float64(n), "ns/component")
		b.ReportMetric(1e9/ns, "vectors/s")
		b.ReportMetric(float64(stride)/ns, "GB/s")
	}
	for _, op := range []string{"Encode", "Decode", "Cosine"} {
		b.Run(fmt.Sprintf("%s/%d/%s", name, n, op), func(b *testing.B) {
			b.ReportAllocs()
			switch op {
			case "Encode":
				for b.Loop() {
					x.Encode(src)
				}
			case "Decode":
				for b.Loop() {
					x.Decode(src)
				}
			case "Cosine":
				for b.Loop() {
					sink = floats.Cosine(x, q)
				}
			}
			report(b, 1)
		})
	}
	for _, layout := range []string{"packed", "separate"} {
		for _, count := range []int{1, 4, 8, 16, 64, 256, 1024, 16384, 0} {
			stream := count == 0 || count > 1024
			label := fmt.Sprintf("Batch%d", count)
			if stream {
				label = "Stream16K"
				if count == 0 {
					label = "Stream64MiB"
					count = ((64<<20)/stride + 256) &^ 255
				}
			}
			b.Run(fmt.Sprintf("%s/%d/%s/%s", name, n, label, layout), func(b *testing.B) {
				r := rand.New(rand.NewPCG(7, 53))
				data := make([][]byte, count)
				if layout == "packed" {
					raw := make([]byte, count*stride+1)[1:]
					for i := range data {
						data[i] = raw[i*stride:][:stride]
					}
				} else {
					for i := range data {
						data[i] = make([]byte, stride+1)[1:]
					}
					r.Shuffle(count, func(i, j int) { data[i], data[j] = data[j], data[i] })
				}
				batch := count
				if stream {
					batch = 256
				}
				rows := make([]V, batch)
				scores := make([]float32, len(rows))
				for i, p := range data {
					if i < 256 {
						for j := range src {
							src[j] = float32(r.NormFloat64())
						}
						view[V](n, p).Encode(src)
					} else {
						copy(p, data[i%256])
					}
					if i < len(rows) {
						rows[i] = view[V](n, p)
					}
				}
				b.ReportAllocs()
				for b.Loop() {
					if !stream {
						floats.CosineBatch(scores, rows, q)
						continue
					}
					for i := 0; i < count; i += 256 {
						for j, p := range data[i : i+256] {
							rows[j] = view[V](n, p)
						}
						floats.CosineBatch(scores, rows[:256], q)
					}
				}
				report(b, count)
			})
		}
	}
}

// BenchmarkConstruction separates conversion, storage and validation costs.
func BenchmarkConstruction(b *testing.B) {
	for _, n := range []int{32, 40, 136, 392, 768, 784, 792, 3072} {
		r := rand.New(rand.NewPCG(19, 42))
		src := make([]float32, n)
		for i := range src {
			src[i] = float32(r.NormFloat64())
		}
		buf := make([]byte, floats.SizeFP32(n))
		run := func(name string, encode, borrow, into, allocate func()) {
			for i, fn := range []func(){encode, borrow, into, allocate} {
				op := [...]string{"Encode", "Borrow", "Into", "Allocate"}[i]
				b.Run(fmt.Sprintf("%s/%d/%s", name, n, op), func(b *testing.B) {
					b.ReportAllocs()
					for b.Loop() {
						fn()
					}
				})
			}
		}
		fp4 := floats.NewFP4(n, buf)
		run("FP4",
			func() { fp4.Encode(src) },
			func() { fp4 = floats.NewFP4(n, buf) },
			func() { fp4 = floats.NewFP4(src, buf) },
			func() { fp4 = floats.NewFP4(src) })
		fp8 := floats.NewFP8(n, buf)
		run("FP8",
			func() { fp8.Encode(src) },
			func() { fp8 = floats.NewFP8(n, buf) },
			func() { fp8 = floats.NewFP8(src, buf) },
			func() { fp8 = floats.NewFP8(src) })
		fp16 := floats.NewFP16(n, buf)
		run("FP16",
			func() { fp16.Encode(src) },
			func() { fp16 = floats.NewFP16(n, buf) },
			func() { fp16 = floats.NewFP16(src, buf) },
			func() { fp16 = floats.NewFP16(src) })
		fp32 := floats.NewFP32(n, buf)
		run("FP32",
			func() { fp32.Encode(src) },
			func() { fp32 = floats.NewFP32(n, buf) },
			func() { fp32 = floats.NewFP32(src, buf) },
			func() { fp32 = floats.NewFP32(src) })
		if n%floats.QBlockSize != 0 {
			continue
		}
		q4 := floats.NewQ4(n, buf)
		run("Q4",
			func() { q4.Encode(src) },
			func() { q4 = floats.NewQ4(n, buf) },
			func() { q4 = floats.NewQ4(src, buf) },
			func() { q4 = floats.NewQ4(src) })
		q8 := floats.NewQ8(n, buf)
		run("Q8",
			func() { q8.Encode(src) },
			func() { q8 = floats.NewQ8(n, buf) },
			func() { q8 = floats.NewQ8(src, buf) },
			func() { q8 = floats.NewQ8(src) })
	}
}

func BenchmarkQ4Sparsity(b *testing.B) {
	blockSparsity(b, floats.NewQ4, floats.SizeQ4)
}

func BenchmarkQ8Sparsity(b *testing.B) {
	blockSparsity(b, floats.NewQ8, floats.SizeQ8)
}

// Place zero blocks independently in each row.
func blockSparsity[V floats.Vector](b *testing.B, newV func([]float32, ...[]byte) V, size func(int) int) {
	for _, percent := range []int{0, 50, 75, 100} {
		b.Run(fmt.Sprintf("Zero%d", percent), func(b *testing.B) {
			const n = 768
			r := rand.New(rand.NewPCG(7, 53))
			q := make([]float32, n)
			for i := range q {
				q[i] = float32(r.NormFloat64())
			}
			rows := make([]V, 256)
			scores := make([]float32, len(rows))
			stride := size(n)
			raw := make([]byte, len(rows)*stride)
			inputs := make([][]float32, len(rows))
			for i := range rows {
				src := make([]float32, n)
				for _, j := range r.Perm(n / floats.QBlockSize)[percent*(n/floats.QBlockSize)/100:] {
					for k := range floats.QBlockSize {
						src[j*floats.QBlockSize+k] = float32(r.NormFloat64())
					}
				}
				inputs[i] = src
				rows[i] = newV(src, raw[i*stride:])
			}
			b.Run("Encode", func(b *testing.B) {
				b.ReportAllocs()
				i := 0
				for b.Loop() {
					rows[i].Encode(inputs[i])
					i = (i + 1) % len(rows)
				}
			})
			b.Run("CosineBatch", func(b *testing.B) {
				b.ReportAllocs()
				for b.Loop() {
					floats.CosineBatch(scores, rows, q)
				}
			})
		})
	}
}
