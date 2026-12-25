package main

import (
	"math"
	"slices"
	"testing"

	"github.com/kelindar/floats"
)

// A change in the input stream would invalidate comparisons across formats.
func TestInputs(t *testing.T) {
	x, q := inputs()
	a, b := inputs()
	if len(x) != size || len(q) != size || size%floats.MXBlockSize != 0 {
		t.Fatal("incomplete benchmark vectors")
	}
	if !slices.Equal(x, a) || !slices.Equal(q, b) || slices.Equal(x, q) {
		t.Fatal("expected two distinct, repeatable input streams")
	}
	// The coarsest format must still have nonzero signal on both sides.
	for _, src := range [][]float32{x, q} {
		v := floats.NewFP4(size)
		v.Encode(src)
		norm := v.Norm()
		if norm == 0 || math.IsNaN(float64(norm)) || math.IsInf(float64(norm), 0) {
			t.Fatalf("invalid FP4 norm %g", norm)
		}
	}
}
