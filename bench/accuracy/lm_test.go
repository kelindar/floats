package main

import (
	"math"
	"slices"
	"testing"

	"github.com/kelindar/floats"
)

func TestGaussianBooks(t *testing.T) {
	for _, k := range []int{15, 16, 255, 256} {
		c := gaussianBook(k)
		for i, v := range c {
			if v != -c[k-1-i] || (i > 0 && v <= c[i-1]) {
				t.Fatalf("invalid %d-level table at %d", k, i)
			}
		}
		if (c[k/2] == 0) != (k%2 == 1) {
			t.Fatalf("wrong zero allocation for %d", k)
		}
		if k%2 == 1 {
			continue
		}

		// The independent study must measure the production scale policy.
		const n = 1536
		x := dataset("heavy", n, 1, 42)
		want, got := make([]float32, n), make([]float32, n)
		if k == 16 {
			v := floats.NewLMFP4(n)
			v.Encode(x)
			v.Decode(got)
			reference(x, want, n, c, "guard", 5.5)
		} else {
			v := floats.NewLMFP8(n)
			v.Encode(x)
			v.Decode(got)
			reference(x, want, n, c, "guard", 4.6)
		}
		if !slices.Equal(want, got) {
			t.Fatalf("guarded %d-level study differs from library", k)
		}
	}
}

func TestReference(t *testing.T) {
	x := []float32{-7, -1.5, -.5, 0, .5, 1.5, 7}
	dst := make([]float32, len(x))
	reference(x, dst, len(x), nil, "integer", 7)
	if !slices.Equal(dst, []float32{-7, -2, 0, 0, 0, 2, 7}) {
		t.Fatal(dst)
	}
	reference(x, dst, len(x), []float32{-1, 0, 1}, "peak", 0)
	if !slices.Equal(dst, []float32{-7, 0, 0, 0, 0, 0, 7}) {
		t.Fatal(dst)
	}
	if _, peak := distortion(x, dst, len(x), 0); peak != 1.5 {
		t.Fatal(peak)
	}

	c := gaussianBook(16)
	prior := math.Inf(1)
	for _, rule := range []string{"guard", "ls1", "ls2"} {
		reference(x, dst, len(x), c, rule, 5.5)
		var sse float64
		for i, z := range x {
			d := float64(z - dst[i])
			sse += d * d
		}
		if sse > prior+1e-6 {
			t.Fatalf("%s increased squared error from %g to %g", rule, prior, sse)
		}
		prior = sse
	}
}
