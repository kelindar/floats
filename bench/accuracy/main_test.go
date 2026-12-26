package main

import (
	"encoding/binary"
	"math"
	"slices"
	"testing"

	"github.com/kelindar/floats"
)

// Compare the independent scalar simulation with the public encoders.
func TestThreshold(t *testing.T) {
	x := dataset("heavy", 1536, 4, 42)
	for _, width := range []int{4, 8} {
		data := make([]byte, len(x)*width/8)
		scales := make([]floats.E8M0, len(x)/block)
		encode(data, scales, x, width, "threshold")
		if width == 4 {
			v := floats.NewMXFP4(len(x))
			v.Encode(x)
			if !slices.Equal(v.Data, data) || !slices.Equal(v.Scales, scales) {
				t.Fatal("MXFP4 differs")
			}
		} else {
			v := floats.NewMXFP8(len(x))
			v.Encode(x)
			if !slices.Equal(v.Data, data) || !slices.Equal(v.Scales, scales) {
				t.Fatal("MXFP8 differs")
			}
		}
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
