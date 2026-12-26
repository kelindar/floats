// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

package main

import (
	"encoding/binary"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/kelindar/floats"
)

func TestPaddedInput(t *testing.T) {
	const n = 100
	raw := make([]byte, 101*n*4)
	for i := range 101 {
		binary.LittleEndian.PutUint32(raw[4*(i*n+n-1):], math.Float32bits(float32(i+1)))
	}
	x, q, err := split(raw, n, 1)
	if err != nil || len(x) != 12800 || len(q) != 128 || q[99] != 101 {
		t.Fatalf("invalid padded split %d, %d, %v", len(x), len(q), err)
	}
	for i := range 101 {
		row := x
		if i == 100 {
			row = q
		} else {
			row = x[i*128:][:128]
		}
		if row[n-1] != float32(i+1) || !slices.Equal(row[n:], make([]float32, 28)) {
			t.Fatalf("invalid row %d", i)
		}
	}
}

func TestReferences(t *testing.T) {
	for _, name := range []string{"INT8", "ScaledFP4", "ScaledFP8"} {
		t.Run(name, func(t *testing.T) {
			out := make([]float32, 4)
			reference([]float32{1, 0, -2, 0}, out, 2, name)
			if !slices.Equal(out, []float32{1, 0, -2, 0}) {
				t.Fatalf("%s: %v", name, out)
			}
		})
	}
}

func TestRecall(t *testing.T) {
	// All rows tie. One high score at the end displaces the last result at every k.
	const count = 101
	x := make([]float32, count)
	for i := range x {
		x[i] = 1
	}
	q := []float32{1}
	scores, top := truth(x, q, 1)
	mae, hits := recall(1, q, func(i int, _ []float32) float32 {
		if i == count-1 {
			return 1
		}
		return 0
	}, scores, top)
	if hits != [3]float64{0, .9, .99} || math.Abs(mae-100.0/count) > 1e-10 {
		t.Fatalf("recall %v, MAE %g", hits, mae)
	}
}

func TestInput(t *testing.T) {
	raw := make([]byte, 101*block*4)
	for i := range 101 {
		binary.LittleEndian.PutUint32(raw[4*i*block:], math.Float32bits(float32(i+1)))
	}
	x, q, err := split(raw, block, 1)
	if err != nil || len(x) != 100*block || len(q) != block || x[99*block] != 100 || q[0] != 101 {
		t.Fatalf("bad split (%d,%d): %v", len(x), len(q), err)
	}
	for _, bad := range []struct{ size, n, queries int }{{len(raw), 0, 1}, {len(raw), block - 1, 1}, {len(raw), block, 0}, {len(raw), block, 2}, {len(raw) - 1, block, 1}, {len(raw) - 4, block, 1}} {
		if _, _, err := split(raw[:bad.size], bad.n, bad.queries); err == nil {
			t.Fatalf("accepted invalid input %+v", bad)
		}
	}
	for _, v := range []float32{0, float32(math.NaN()), float32(math.Inf(1))} {
		binary.LittleEndian.PutUint32(raw, math.Float32bits(v))
		if _, _, err := split(raw, block, 1); err == nil {
			t.Fatalf("accepted row with value %g", v)
		}
	}
}

func TestTopTen(t *testing.T) {
	scores := []float32{1, float32(math.NaN()), -1, 4, 2, 1, 3, -3, 1, -7, 9, 12, 11}
	if got := topTen(scores); got != [10]int{11, 12, 10, 3, 6, 4, 0, 5, 8, 1} {
		t.Fatalf("unstable ranking %v", got)
	}
}

// BenchmarkRetrieval includes borrowing unaligned rows, scoring batches of
// 256, and selecting the top ten. Rotate through the held-out queries.
func BenchmarkRetrieval(b *testing.B) {
	dir := os.Getenv("FLOATS_DATA")
	if dir == "" {
		b.Skip("set FLOATS_DATA to the directory of .f32 datasets")
	}
	for _, d := range []struct {
		name          string
		dims, queries int
	}{{"glove", 100, 128}, {"food", 1536, 100}, {"fashion", 784, 128}} {
		b.Run(d.name, func(b *testing.B) {
			src, err := os.ReadFile(filepath.Join(dir, d.name+".f32"))
			if err != nil {
				b.Fatal(err)
			}
			x, q, err := split(src, d.dims, d.queries)
			if err != nil {
				b.Fatal(err)
			}
			stride := len(q) / d.queries
			for _, layout := range []string{"packed", "shuffle"} {
				benchmarkRows[floats.Q4](b, "Q4/"+layout, x, q, stride, stride, layout == "shuffle")
				benchmarkRows[floats.Q8](b, "Q8/"+layout, x, q, stride, stride, layout == "shuffle")
				benchmarkRows[floats.FP16](b, "FP16/"+layout, x, q, stride, d.dims, layout == "shuffle")
			}
		})
	}
}

func benchmarkRows[V floats.Vector](b *testing.B, name string, x, q []float32, stride, n int, shuffle bool) {
	b.Run(name, func(b *testing.B) {
		// A variadic call through a function value makes the buffer argument escape.
		view := func(raw ...[]byte) V {
			var v V
			switch any(v).(type) {
			case floats.FP16:
				return any(floats.NewFP16(n, raw...)).(V)
			case floats.Q4:
				return any(floats.NewQ4(n, raw...)).(V)
			default:
				return any(floats.NewQ8(n, raw...)).(V)
			}
		}
		size := len(view().Bytes())
		count := len(x) / stride
		data := make([]byte, size*count+1)[1:]
		rows := make([][]byte, count)
		for i := range rows {
			rows[i] = data[i*size:][:size]
			view(rows[i]).Encode(x[i*stride:][:n])
		}
		if shuffle {
			rand.New(rand.NewPCG(7, 53)).Shuffle(count, func(i, j int) { rows[i], rows[j] = rows[j], rows[i] })
		}
		var batch [256]V
		scores := make([]float32, count)
		b.ReportAllocs()
		idx := 0
		for b.Loop() {
			query := q[idx:][:n]
			for i := 0; i < count; i += len(batch) {
				end := min(count, i+len(batch))
				for j := i; j < end; j++ {
					batch[j-i] = view(rows[j])
				}
				floats.CosineBatch(scores[i:end], batch[:end-i], query)
			}
			winners = topTen(scores)
			idx = (idx + stride) % len(q)
		}
	})
}
