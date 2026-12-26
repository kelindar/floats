// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

package main

import (
	"encoding/binary"
	"math"
	"slices"
	"testing"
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
