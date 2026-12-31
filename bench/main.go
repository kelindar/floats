// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

// Command bench measures the public API of the adjacent floats checkout.
package main

import (
	"flag"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/kelindar/bench"
	"github.com/kelindar/floats"
	reference "github.com/x448/float16"
)

type vector[V any] interface {
	floats.Vector
	Equal(V) bool
}

var (
	length        = flag.Int("size", defaultSize, "vector length (positive multiple of 32)")
	prefix        = flag.String("bench", "", "benchmark name prefix")
	samples       = flag.Int("samples", 20, "samples per case")
	duration      = flag.Duration("duration", 10*time.Millisecond, "sample duration")
	file          = flag.String("file", "bench.gob", "saved measurements")
	dry           = flag.Bool("n", false, "leave saved measurements unchanged")
	result, other float32
	matched       bool
)

func main() {
	flag.Parse()
	if *length <= 0 || *length%floats.QBlockSize != 0 {
		fmt.Fprintln(os.Stderr, "-size must be a positive multiple of", floats.QBlockSize)
		os.Exit(2)
	}
	opts := []bench.Option{
		bench.WithFile(*file), bench.WithFilter(*prefix),
		bench.WithSamples(*samples), bench.WithDuration(*duration),
		bench.WithReference(), bench.WithSeed(42),
	}
	if *dry {
		opts = append(opts, bench.WithDryRun())
	}
	bench.Run(func(b *bench.B) {
		scalar(b)
		borrow(b, *length)
		x, q := inputs(*length)
		measure(b, "FP4", floats.NewFP4, x, q)
		measure(b, "FP8", floats.NewFP8, x, q)
		measure(b, "FP16", floats.NewFP16, x, q)
		measure(b, "FP32", floats.NewFP32, x, q)
		measure(b, "Q4", floats.NewQ4, x, q)
		measure(b, "Q8", floats.NewQ8, x, q)
		q4, q8 := floats.NewQ4(len(x)), floats.NewQ8(len(q))
		q4.Encode(x)
		q8.Encode(q)
		f4, f8, f16 := floats.NewFP4(len(x)), floats.NewFP8(len(q)), floats.NewFP16(len(q))
		f4.Encode(x)
		f8.Encode(q)
		f16.Encode(q)
		// Leave 31 elements after the last full SIMD block.
		n := len(x) - 1
		t4, t8, t16 := floats.NewFP4(x[:n]), floats.NewFP8(x[:n]), floats.NewFP16(x[:n])
		b.Run(label("QuadranceTail/FP4", n), func(int) { result = t4.Quadrance(q[:n]) })
		b.Run(label("QuadranceTail/FP8", n), func(int) { result = t8.Quadrance(q[:n]) })
		b.Run(label("QuadranceTail/FP16", n), func(int) { result = t16.Quadrance(q[:n]) })
		b.Run(label("Pair/Dot/FP4-FP8", len(x)), func(int) { result = f4.Dot(f8) })
		b.Run(label("Pair/Cosine/FP4-FP8", len(x)), func(int) { result = f4.Cosine(f8) })
		b.Run(label("Pair/Cosine/FP16-Q4", len(x)), func(int) { result = f16.Cosine(q4) })
		b.Run(label("Pair/DotNorm/FP4-FP4", len(x)), func(int) { result, other = f4.DotNorm(f4) })
		b.Run(label("Pair/DotNorm/FP8-FP8", len(x)), func(int) { result, other = f8.DotNorm(f8) })
		b.Run(label("Pair/Dot/Q4-Q8", len(x)), func(int) { result = q4.Dot(q8) })
		b.Run(label("Pair/Cosine/Q4-Q8", len(x)), func(int) { result = q4.Cosine(q8) })
		b.Run(label("Pair/DotNorm/Q4-Q8", len(x)), func(int) { result, other = q4.DotNorm(q8) })
		b.Run(label("Pair/DotNorm/Q8-Q4", len(x)), func(int) { result, other = q8.DotNorm(q4) })
		b.Run(label("Pair/DotNorm/Q4-Q4", len(x)), func(int) { result, other = q4.DotNorm(q4) })
		b.Run(label("Pair/DotNorm/Q8-Q8", len(x)), func(int) { result, other = q8.DotNorm(q8) })
		b.Run(label("Pair/Quadrance/FP4-FP8", len(x)), func(int) { result = f4.Quadrance(f8) })
		b.Run(label("Pair/Quadrance/FP16-Q4", len(x)), func(int) { result = f16.Quadrance(q4) })
		b.Run(label("Pair/Quadrance/Q4-Q8", len(x)), func(int) { result = q4.Quadrance(q8) })
		iterate(b, x)
	}, opts...)
}

const defaultSize = 4096

// Keep saved comparisons separate when a non-default length is selected.
func label(name string, n int) string {
	if n == defaultSize {
		return name
	}
	return name + "/" + strconv.Itoa(n)
}

func inputs(size int) ([]float32, []float32) {
	r := rand.New(rand.NewPCG(11, 12))
	x, q := make([]float32, size), make([]float32, size)
	for i := range x {
		x[i] = float32(r.NormFloat64())
		q[i] = float32(r.NormFloat64())
	}
	return x, q
}

// Call each constructor directly so the compiler can see the lifetime
// of its variadic argument. An indirect call can make that argument escape.
func borrow(b *bench.B, n int) {
	if !strings.HasPrefix("Borrow/", *prefix) && !strings.HasPrefix(*prefix, "Borrow/") {
		return
	}
	buf := make([]byte, floats.SizeFP32(n))
	run := func(name string, construct func()) {
		b.RunN(label("Borrow/"+name, n), func(int) int {
			for range 128 {
				construct()
			}
			return 128
		})
	}
	run("FP4", func() { runtime.KeepAlive(floats.NewFP4(n, buf)) })
	run("FP8", func() { runtime.KeepAlive(floats.NewFP8(n, buf)) })
	run("FP16", func() { runtime.KeepAlive(floats.NewFP16(n, buf)) })
	run("FP32", func() { runtime.KeepAlive(floats.NewFP32(n, buf)) })
	run("Q4", func() { runtime.KeepAlive(floats.NewQ4(n, buf)) })
	run("Q8", func() { runtime.KeepAlive(floats.NewQ8(n, buf)) })
}

func measure[V vector[V]](b *bench.B, name string, newVector func(int, ...[]byte) V, a, q []float32) {
	size := len(a)
	x, y := newVector(size), newVector(size)
	x.Encode(a)
	y.Encode(q)
	out := make([]float32, size)
	var enc, dec func(int)
	if name == "FP16" {
		ref := make([]reference.Float16, size)
		enc = func(int) {
			for i, v := range a {
				ref[i] = reference.Fromfloat32(v)
			}
		}
		dec = func(int) {
			for i, v := range ref {
				out[i] = v.Float32()
			}
		}
		enc(0)
	}
	if name == "Q4" || name == "Q8" {
		// Use a separate destination so a filtered run cannot alter later scores.
		row := newVector(size)
		zeros := make([]float32, size)
		bad := append([]float32(nil), a...)
		bad[size-1] = float32(math.Inf(1))
		b.Run("EncodeZero/"+label(name, size), func(int) { row.Encode(zeros) })
		b.Run("EncodeNonfinite/"+label(name, size), func(int) { row.Encode(bad) })
	}
	name = label(name, size)
	b.Run("Encode/"+name, func(int) { x.Encode(a) }, enc)
	b.Run("Decode/"+name, func(int) { x.Decode(out) }, dec)
	b.Run("Dot/"+name, func(int) { result = floats.Dot(x, y) })
	b.Run("Dot32/"+name, func(int) { result = floats.Dot(x, q) })
	// Alternate the fused and separate reductions on the same encoded row.
	b.RunN("DotNorm/"+name, func(int) int {
		for range 128 {
			result, other = floats.DotNorm(x, q)
		}
		return 128
	}, func(int) int {
		for range 128 {
			result, other = floats.Dot(x, q), floats.Dot(x, x)
		}
		return 128
	})
	if strings.HasPrefix("Equal/"+name, *prefix) {
		other := newVector(size)
		other.Encode(a)
		b.Run("Equal/"+name, func(int) { matched = x.Equal(other) }, func(int) {
			matched = true
			for i := range size {
				if x.At(i) != other.At(i) {
					matched = false
					break
				}
			}
		})
	}
	scratch := make([]float32, size)
	if strings.HasPrefix("Convert/"+name+"/toFP16", *prefix) || strings.HasPrefix("Convert/"+name+"/fromFP16", *prefix) {
		half := floats.NewFP16(size)
		half.Encode(a)
		b.Run("Convert/"+name+"/toFP16", func(int) { floats.Convert(half, x) }, func(int) { x.Decode(scratch); half.Encode(scratch) })
		b.Run("Convert/"+name+"/fromFP16", func(int) { floats.Convert(y, half) }, func(int) { half.Decode(scratch); y.Encode(scratch) })
		y.Encode(q)
	}
	b.Run("Axpy/"+name, func(int) { x.Axpy(out, .125) }, func(int) {
		x.Decode(scratch)
		for i, v := range scratch {
			out[i] += .125 * v
		}
	})
	if strings.HasPrefix("DotBatch/"+name, *prefix) || strings.HasPrefix("CosineBatch/"+name, *prefix) {
		// Separate row storage and one query, with a bounded working set.
		rows := make([]V, max(1, min(64, (1<<22)/size)))
		scores := make([]float32, len(rows))
		for i := range rows {
			rows[i] = newVector(size)
			rows[i].Encode(a)
		}
		b.Run("DotBatch/"+name, func(int) { floats.DotBatch(scores, rows, q) }, func(int) {
			for i, row := range rows {
				scores[i] = floats.Dot(row, q)
			}
		})
		b.Run("CosineBatch/"+name, func(int) { floats.CosineBatch(scores, rows, q) }, func(int) {
			for i, row := range rows {
				scores[i] = floats.Cosine(row, q)
			}
		})
	}
	b.Run("Sum/"+name, func(int) { result = x.Sum() })
	b.Run("Norm/"+name, func(int) { result = x.Norm() })
	b.Run("Cosine32/"+name, func(int) { result = floats.Cosine(x, q) })
	b.Run("Cosine/"+name, func(int) { result = floats.Cosine(x, y) })
	b.Run("QuadranceQuery/"+name, func(int) { result = floats.Quadrance(x, q) })
	b.Run("Quadrance/"+name, func(int) { result = floats.Quadrance(x, y) })
	b.Run("MinMax/"+name, func(int) { result, other = x.MinMax() })
	b.Run("Normalize/"+name, func(int) { x.Normalize(out) })
	b.Run("Scale/"+name, func(int) { x.Scale(-1) })
	scan := "ScanDot32/" + name
	scanNorm := "ScanDotNorm/" + name
	if !strings.HasPrefix(scan, *prefix) && !strings.HasPrefix(scanNorm, *prefix) {
		return
	}
	// Stream up to 128 Mi elements with one hot query. Keep all row storage
	// distinct, even though the 16 input patterns repeat.
	rows := make([]V, max(1, min(1<<15, (1<<27)/size)))
	weights := make([]float32, min(16, len(rows))*size)
	r := rand.New(rand.NewPCG(21, 17))
	for i := range weights {
		weights[i] = float32(r.NormFloat64())
	}
	for i := range rows {
		rows[i] = newVector(size)
		start := i % 16 * size
		rows[i].Encode(weights[start : start+size])
	}
	b.Run(scan, func(int) {
		var sum float32
		for _, row := range rows {
			sum += floats.Dot(row, q)
		}
		result = sum
	})
	b.Run(scanNorm, func(int) {
		var dot, norm float32
		for _, row := range rows {
			d, n := floats.DotNorm(row, q)
			dot += d
			norm += n
		}
		result, other = dot, norm
	}, func(int) {
		var dot, norm float32
		for _, row := range rows {
			dot += floats.Dot(row, q)
			norm += floats.Dot(row, row)
		}
		result, other = dot, norm
	})
}

func scalar(b *bench.B) {
	const n = 65536
	for _, name := range []string{"weights", "uniform", "sparse", "mixed", "bits"} {
		if !strings.HasPrefix("Scalar/"+name+"/", *prefix) && !strings.HasPrefix(*prefix, "Scalar/"+name+"/") {
			continue
		}
		r := rand.New(rand.NewPCG(1, 2))
		x, h := make([]float32, n), make([]uint16, n)
		for i := range x {
			switch name {
			case "weights":
				x[i] = float32(r.NormFloat64() * .02)
			case "uniform":
				x[i] = 2*r.Float32() - 1
			case "sparse":
				if i%10 == 0 {
					x[i] = float32(r.NormFloat64())
				}
			case "mixed":
				x[i] = math.Float32frombits(r.Uint32())
				if i%2 == 0 {
					x[i] = float32(r.NormFloat64()) * 0x1p-15
				}
			case "bits":
				x[i] = math.Float32frombits(r.Uint32())
			}
			h[i] = reference.Fromfloat32(x[i]).Bits()
			if name == "bits" {
				h[i] = uint16(r.Uint32())
			}
		}
		out, small, dst := make([]uint16, n), make([]byte, n), make([]float32, n)
		key := "Scalar/" + name + "/"
		b.RunN(key+"New4", func(int) int {
			for i, v := range x {
				small[i] = floats.New4(v).Bits()
			}
			return n
		})
		b.RunN(key+"New8", func(int) int {
			for i, v := range x {
				small[i] = floats.New8(v).Bits()
			}
			return n
		})
		b.RunN(key+"New16", func(int) int {
			for i, v := range x {
				out[i] = floats.New16(v).Bits()
			}
			return n
		}, func(int) int {
			for i, v := range x {
				out[i] = reference.Fromfloat32(v).Bits()
			}
			return n
		})
		b.RunN(key+"Decode16", func(int) int {
			for i, v := range h {
				dst[i] = floats.FromBits16(v).Float32()
			}
			return n
		}, func(int) int {
			for i, v := range h {
				dst[i] = reference.Frombits(v).Float32()
			}
			return n
		})
	}
}

// Keep concrete receivers so the compiler can inline iterator closures.
func iterate(b *bench.B, a []float32) {
	size := len(a)
	{
		x := floats.NewFP4(size)
		x.Encode(a)
		b.Run(label("All/FP4", size), func(int) {
			var s float32
			for _, v := range x.All() {
				s += v
			}
			result = s
		},
			func(int) {
				var s float32
				for i := range size {
					s += x.At(i)
				}
				result = s
			})
	}
	{
		x := floats.NewFP8(size)
		x.Encode(a)
		b.Run(label("All/FP8", size), func(int) {
			var s float32
			for _, v := range x.All() {
				s += v
			}
			result = s
		},
			func(int) {
				var s float32
				for i := range size {
					s += x.At(i)
				}
				result = s
			})
	}
	{
		x := floats.NewFP16(size)
		x.Encode(a)
		b.Run(label("All/FP16", size), func(int) {
			var s float32
			for _, v := range x.All() {
				s += v
			}
			result = s
		},
			func(int) {
				var s float32
				for i := range size {
					s += x.At(i)
				}
				result = s
			})
	}
	{
		x := floats.NewQ4(size)
		x.Encode(a)
		b.Run(label("All/Q4", size), func(int) {
			var s float32
			for _, v := range x.All() {
				s += v
			}
			result = s
		},
			func(int) {
				var s float32
				for i := range size {
					s += x.At(i)
				}
				result = s
			})
	}
	{
		x := floats.NewQ8(size)
		x.Encode(a)
		b.Run(label("All/Q8", size), func(int) {
			var s float32
			for _, v := range x.All() {
				s += v
			}
			result = s
		},
			func(int) {
				var s float32
				for i := range size {
					s += x.At(i)
				}
				result = s
			})
	}
}
