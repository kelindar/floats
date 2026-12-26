// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

package main

import (
	"encoding/gob"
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
