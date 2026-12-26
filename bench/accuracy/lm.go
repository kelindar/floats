package main

import (
	"encoding/binary"
	"fmt"
	"math"
	"slices"
	"time"

	"github.com/kelindar/bench"

	"github.com/kelindar/floats"
)

// Compare library encoders and Cosine32 directly. Only the reference
// formats and policy experiments score reconstructed float32 rows.
func compareFormats(kind string, n int, x, q []float32) {
	decoded := make([]float32, len(x))
	report := reporter(kind, n, x, q, decoded)
	library(x, decoded, n, 16, "FP16", floats.SizeFP16(n), floats.NewFP16, 65504, report)
	library(x, decoded, n, 8, "FP8", floats.SizeFP8(n), floats.NewFP8, 448, report)
	library(x, decoded, n, 4, "FP4", floats.SizeFP4(n), floats.NewFP4, 6, report)
	library(x, decoded, n, 8, "MXFP8", floats.SizeMXFP8(n), floats.NewMXFP8, 448, report)
	library(x, decoded, n, 4, "MXFP4", floats.SizeMXFP4(n), floats.NewMXFP4, 6, report)

	// NF4 uses the fixed 16-value NormalFloat table, here with a
	// per-vector absolute maximum for comparability to INT4 and LMFP4.
	nf := []float32{-1, -.6961928, -.52507305, -.3949175, -.28444138, -.18477343, -.091050036, 0, .0795803, .1609302, .2461123, .33791524, .44070983, .562617, .72295684, 1}
	report(4, "NF4", reference(x, decoded, n, nf, "peak", 0), nil)
	for _, w := range []int{4, 8} {
		report(w, fmt.Sprintf("INT%d", w), reference(x, decoded, n, nil, "integer", float32(int(1)<<(w-1)-1)), nil)
	}
	library(x, decoded, n, 8, "LMFP8", floats.SizeLMFP8(n), floats.NewLMFP8, 4.6035357, report)
	library(x, decoded, n, 4, "LMFP4", floats.SizeLMFP4(n), floats.NewLMFP4, 2.7325895, report)
}

type reportFunc func(int, string, int, func(int, []float32) float32)

func library[V floats.Vector](x, decoded []float32, n, w int, name string, size int, newVector func(int, ...[]byte) V, limit float32, report reportFunc) {
	rows := make([]V, len(x)/n)
	raw := make([]byte, size*len(rows))
	var sat int
	for i := range rows {
		buf := raw[i*size:][:size]
		v := newVector(n, buf)
		src := x[i*n:][:n]
		v.Encode(src)
		v.Decode(decoded[i*n:][:n])
		rows[i] = v

		// Saturation counts magnitudes outside each format's range,
		// including the actual scale bytes emitted by the encoder.
		for j := range n / block {
			peak := limit
			switch name {
			case "MXFP4", "MXFP8":
				peak *= floats.E8M0(buf[size-n/block+j]).Float32()
			case "LMFP4", "LMFP8":
				peak *= math.Float32frombits(binary.LittleEndian.Uint32(buf[size-4:]))
			}
			for _, z := range src[j*block:][:block] {
				if z > peak || z < -peak {
					sat++
				}
			}
		}
	}
	report(w, name, sat, func(i int, q []float32) float32 { return rows[i/n].Cosine32(q) })
}

func reporter(kind string, n int, x, q, decoded []float32) reportFunc {
	exact, top := truth(x, q, n)
	return func(w int, name string, sat int, score func(int, []float32) float32) {
		if score == nil {
			inv := make([]float64, len(x)/n)
			for i := range inv {
				row := decoded[i*n:][:n]
				inv[i] = 1 / math.Sqrt(dot(row, row))
			}
			queryInv := make(map[*float32]float64, len(q)/n)
			for j := range len(q) / n {
				row := q[j*n:][:n]
				queryInv[&row[0]] = 1 / math.Sqrt(dot(row, row))
			}
			score = func(i int, row []float32) float32 {
				return float32(dot(decoded[i:][:n], row) * inv[i/n] * queryInv[&row[0]])
			}
		}
		mae, rates := recall(n, q, score, exact, top)
		stats, peak := distortion(x, decoded, n, sat)
		fmt.Printf("%s,%d,%d,%d,%d,%s%s,%.9g,%.9g,%.9g,%.9g,%.9g\n", kind, n, len(x)/n, len(q)/n, w, name, stats, mae, rates[0], rates[1], rates[2], peak)
	}
}

// The reference routines below assume finite, nonzero rows in the test range.
func reference(x, dst []float32, n int, book []float32, rule string, cut float32) int {
	var boundaries [255]float32
	cuts := boundaries[:max(0, len(book)-1)]
	for i := range cuts {
		cuts[i] = (book[i] + book[i+1]) / 2
	}
	var sat int
	for j := range len(x) / n {
		row, out := x[j*n:][:n], dst[j*n:][:n]
		var peak float32
		for _, z := range row {
			peak = max(peak, z, -z)
		}
		if rule == "integer" {
			step := peak / cut
			for i, z := range row {
				out[i] = float32(math.RoundToEven(float64(z/step))) * step
			}
			continue
		}
		end := book[len(book)-1]
		scale := float32(math.Sqrt(dot(row, row) / float64(n)))
		switch rule {
		case "peak":
			scale = peak / end
		case "guard", "ls1", "ls2":
			scale = max(scale, peak/cut)
		}
		passes := 1
		if rule == "ls2" {
			passes = 2
		}
		for range passes {
			for i, z := range row {
				k, _ := slices.BinarySearch(cuts, z/scale)
				out[i] = book[k]
			}
			if rule == "ls1" || rule == "ls2" {
				scale = float32(dot(row, out) / dot(out, out))
			}
		}
		for i, z := range row {
			if z > scale*end || z < -scale*end {
				sat++
			}
			out[i] *= scale
		}
	}
	return sat
}

func guard(w int) float32 {
	if w == 4 {
		return 5.5
	}
	return 4.6
}

// Measure the extra work of scale refinement independently of SIMD.
func scaleCosts() {
	const n = 1536
	x, out := dataset("gaussian", n, 64, 42), make([]float32, n)
	bench.Run(func(b *bench.B) {
		for _, w := range []int{4, 8} {
			book := gaussianBook(1 << w)
			run := func(rule string) func(int) {
				return func(i int) { reference(x[(i%64)*n:][:n], out, n, book, rule, guard(w)) }
			}
			for _, rule := range []string{"rms", "peak", "guard", "ls1", "ls2"} {
				b.Run(fmt.Sprintf("%d/%s/%d", w, rule, n), run(rule), run("guard"))
			}
		}
	}, bench.WithSamples(31), bench.WithDuration(6*time.Millisecond), bench.WithSeed(42), bench.WithReference(), bench.WithDryRun())
}

func compareScales() func(string, int, []float32, []float32) {
	books := map[int][]float32{}
	for _, k := range []int{15, 16, 255, 256} {
		books[k] = gaussianBook(k)
	}
	return func(kind string, n int, x, q []float32) {
		decoded := make([]float32, len(x))
		report := reporter(kind, n, x, q, decoded)
		for _, w := range []int{4, 8} {
			book, zero := books[1<<w], books[1<<w-1]
			cut := guard(w)
			for _, rule := range []string{"rms", "peak", "guard", "ls1", "ls2"} {
				report(w, rule, reference(x, decoded, n, book, rule, cut), nil)
			}
			report(w, "zero", reference(x, decoded, n, zero, "guard", cut), nil)
			report(w, "zero-peak", reference(x, decoded, n, zero, "guard", zero[len(zero)-1]), nil)
			for _, alt := range []float32{4.25, 6} {
				report(w, fmt.Sprintf("guard-%g", alt), reference(x, decoded, n, book, "guard", alt), nil)
			}
		}
	}
}

// Independent Lloyd iteration for experimental codebooks. Odd sizes
// pin the middle centroid to zero. Compute the positive half only.
func gaussianBook(k int) []float32 {
	a := make([]float64, k/2)
	for i := range a {
		a[i] = 4 * float64(i+1) / float64(len(a))
	}
	for range 1000000 {
		lo, delta := 0., 0.
		if k%2 == 1 {
			lo = a[0] / 2
		}
		for i, v := range a {
			hi := math.Inf(1)
			if i+1 < len(a) {
				hi = (v + a[i+1]) / 2
			}
			mass := math.Erfc(lo/math.Sqrt2) - math.Erfc(hi/math.Sqrt2)
			a[i] = math.Sqrt(2/math.Pi) * (math.Exp(-lo*lo/2) - math.Exp(-hi*hi/2)) / mass
			delta = max(delta, math.Abs(a[i]-v))
			lo = hi
		}
		if delta < 1e-12 {
			b := make([]float32, k)
			for i, v := range a {
				b[k/2-i-1], b[(k+1)/2+i] = -float32(v), float32(v)
			}
			return b
		}
	}
	panic("Lloyd-Max iteration failed to converge")
}
