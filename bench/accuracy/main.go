// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

// Command accuracy measures quantization distortion and exact-search recall.
package main

import (
	"cmp"
	"encoding/binary"
	"flag"
	"fmt"
	"log"
	"math"
	"math/rand/v2"
	"os"
	"slices"
	"sync"
	"time"

	"github.com/kelindar/bench"
	"github.com/kelindar/floats"
)

const block = floats.QBlockSize

func dataset(kind string, n, count int, seed uint64) []float32 {
	r := rand.New(rand.NewPCG(seed, uint64(n)))
	x := make([]float32, n*count)
	for row := range count {
		values := x[row*n:][:n]
		var norm float64
		for i := range values {
			v := r.NormFloat64()
			switch kind {
			case "uniform":
				v = 2*r.Float64() - 1
			case "heavy":
				v *= math.Exp(1.5 * r.NormFloat64())
			case "sparse":
				if r.Float64() < .95 && i != row%n {
					v = 0
				}
			case "outliers":
				if r.Float64() < .01 {
					v *= 40
				}
			case "blocks":
				v = math.Ldexp(v, (i/block)%11-5)
			}
			values[i] = float32(v)
			norm += v * v
		}
		scale := 1 / math.Sqrt(norm)
		if kind == "global" {
			scale = math.Ldexp(scale, row%17-8)
		}
		for i, v := range values {
			values[i] = float32(float64(v) * scale)
		}
	}
	return x
}

func dot(a, b []float32) float64 {
	var sum float64
	for i, v := range a {
		sum += float64(v) * float64(b[i])
	}
	return sum
}

func rank(scores []float64, ids []int) []int {
	for i := range ids {
		ids[i] = i
	}
	slices.SortFunc(ids, func(i, j int) int {
		if scores[i] == scores[j] {
			return i - j
		}
		return cmp.Compare(scores[j], scores[i])
	})
	return ids[:100]
}

// Use two workers and aggregate scores in query order.
func parallel(count int, f func(int)) {
	var wg sync.WaitGroup
	for start := range 2 {
		wg.Go(func() {
			for i := start; i < count; i += 2 {
				f(i)
			}
		})
	}
	wg.Wait()
}

func truth(x, q []float32, n int) ([]float64, []int) {
	count := len(x) / n
	inv := make([]float64, count)
	for i := range inv {
		r := x[i*n:][:n]
		inv[i] = 1 / math.Sqrt(dot(r, r))
	}
	scores := make([]float64, count*(len(q)/n))
	top := make([]int, 100*(len(q)/n))
	parallel(len(q)/n, func(j int) {
		query := q[j*n:][:n]
		scale := 1 / math.Sqrt(dot(query, query))
		row := scores[j*count:][:count]
		for i := range row {
			row[i] = dot(x[i*n:][:n], query) * inv[i] * scale
		}
		copy(top[j*100:], rank(row, make([]int, count)))
	})
	return scores, top
}

func recall(n int, q []float32, score func(int, []float32) float32, truth []float64, top []int) (float64, [3]float64) {
	queries := len(q) / n
	count := len(truth) / queries
	hits := make([][3]int, queries)
	errors := make([]float64, queries)
	parallel(queries, func(j int) {
		scores := make([]float64, count)
		query := q[j*n:][:n]
		for i := range scores {
			s := float64(score(i*n, query))
			if math.IsNaN(s) {
				s = 0
			}
			scores[i] = s
			errors[j] += math.Abs(s - truth[j*count+i])
		}
		found := rank(scores, make([]int, count))
		for i, k := range []int{1, 10, 100} {
			for _, id := range top[j*100:][:k] {
				if slices.Contains(found[:k], id) {
					hits[j][i]++
				}
			}
		}
	})
	var mae float64
	var rates [3]float64
	for j, h := range hits {
		mae += errors[j]
		for i, k := range []int{1, 10, 100} {
			rates[i] += float64(h[i]) / float64(k*queries)
		}
	}
	return mae / float64(len(truth)), rates
}

func distortion(x, decoded []float32, n, sat int) (string, float64) {
	var err, norm, cos, peak float64
	var uf, zero int
	for i, v := range x {
		if v != 0 && decoded[i] == 0 {
			uf++
		}
		d := float64(v) - float64(decoded[i])
		peak = max(peak, math.Abs(d))
		err += d * d
		norm += float64(v) * float64(v)
	}
	for i := range len(x) / n {
		r, h := x[i*n:][:n], decoded[i*n:][:n]
		norm := math.Sqrt(dot(r, r) * dot(h, h))
		if norm == 0 {
			zero++
			cos++
			continue
		}
		cos += 1 - dot(r, h)/norm
	}
	count := len(x) / n
	return fmt.Sprintf(",%.9g,%.9g,%.9g,%.9g,%.9g,%d", err/float64(len(x)), math.Sqrt(err/norm), cos/float64(count), float64(sat)/float64(len(x)), float64(uf)/float64(len(x)), zero), peak
}

// The last queries rows are held out. Validate dimensions before any
// multiplication, and reject undefined ground-truth cosine scores.
func split(raw []byte, n, queries int) ([]float32, []float32, error) {
	if n <= 0 || queries <= 0 {
		return nil, nil, fmt.Errorf("dimensions and queries must be positive")
	}
	total := len(raw) / 4
	count := total / n
	if len(raw)%4 != 0 || total%n != 0 || count-queries < 100 {
		return nil, nil, fmt.Errorf("expected complete rows and at least 100 candidates after holding out queries")
	}
	stride := (n + block - 1) / block * block
	if count > math.MaxInt/stride {
		return nil, nil, fmt.Errorf("padded data too large")
	}
	values := make([]float32, count*stride)
	for i := range total / n {
		row := values[i*stride:][:n]
		for j := range row {
			row[j] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*(i*n+j):]))
		}
		norm := dot(row, row)
		if norm == 0 || math.IsNaN(norm) || math.IsInf(norm, 0) {
			return nil, nil, fmt.Errorf("row %d is zero or nonfinite", i)
		}
	}
	end := (count - queries) * stride
	return values[:end:end], values[end:], nil
}

func measure(kind string, n int, x, q []float32) {
	decoded := make([]float32, len(x))
	exact, top := truth(x, q, n)
	report := func(name string, size, sat int, score func(int, []float32) float32) {
		mae, rates := recall(n, q, score, exact, top)
		stats, peak := distortion(x, decoded, n, sat)
		fmt.Printf("%s,%d,%d,%d,%d,%s%s,%.9g,%.9g,%.9g,%.9g,%.9g\n", kind, n, len(x)/n, len(q)/n, size, name, stats, mae, rates[0], rates[1], rates[2], peak)
	}
	library(x, decoded, n, "FP16", floats.SizeFP16(n), floats.NewFP16, 65504, report)
	library(x, decoded, n, "FP8", floats.SizeFP8(n), floats.NewFP8, 448, report)
	library(x, decoded, n, "FP4", floats.SizeFP4(n), floats.NewFP4, 6, report)
	library(x, decoded, n, "Q8", floats.SizeQ8(n), floats.NewQ8, 127, report)
	library(x, decoded, n, "Q4", floats.SizeQ4(n), floats.NewQ4, 7, report)
	for _, name := range []string{"INT8", "ScaledFP8", "ScaledFP4"} {
		size := n + 4
		if name == "ScaledFP4" {
			size = n/2 + 4
		}
		sat := reference(x, decoded, n, name)
		norms := make([]float64, len(x)/n)
		for i := range norms {
			v := decoded[i*n:][:n]
			norms[i] = dot(v, v)
		}
		queryNorms := make(map[*float32]float64)
		for i := range len(q) / n {
			v := q[i*n:][:n]
			queryNorms[&v[0]] = dot(v, v)
		}
		report(name, size, sat, func(i int, row []float32) float32 {
			h := decoded[i:][:n]
			return float32(dot(h, row) / math.Sqrt(norms[i/n]*queryNorms[&row[0]]))
		})
	}
}

// Score compressed rows with the library. Decode once for reconstruction metrics.
func library[V floats.Vector](x, decoded []float32, n int, name string, size int, newVector func(int, ...[]byte) V, limit float32, report func(string, int, int, func(int, []float32) float32)) {
	rows := make([]V, len(x)/n)
	raw := make([]byte, size*len(rows))
	sat := 0
	for i := range rows {
		buf := raw[i*size:][:size]
		v := newVector(n, buf)
		src := x[i*n:][:n]
		v.Encode(src)
		v.Decode(decoded[i*n:][:n])
		rows[i] = v

		// Compare with the stored reconstruction interval, including signed Q4 scales.
		for j := range n / block {
			lo, hi := -limit, limit
			if name == "Q4" || name == "Q8" {
				offset := j * (size / (n / block))
				scale := floats.FromBits16(binary.LittleEndian.Uint16(buf[offset:])).Float32()
				if name == "Q4" {
					lo = -8
				}
				lo, hi = min(lo*scale, hi*scale), max(lo*scale, hi*scale)
			}
			for _, z := range src[j*block:][:block] {
				if z < lo || z > hi {
					sat++
				}
			}
		}
	}
	report(name, size, sat, func(i int, q []float32) float32 { return floats.Cosine(rows[i/n], q) })
}

// Reference-only peak scaling with one float32 scale per nonzero row.
func reference(x, dst []float32, n int, name string) int {
	var sat int
	limit := float32(127)
	switch name {
	case "ScaledFP4":
		limit = 6
	case "ScaledFP8":
		limit = 448
	}
	for j := range len(x) / n {
		row, out := x[j*n:][:n], dst[j*n:][:n]
		var peak float32
		for _, z := range row {
			peak = max(peak, z, -z)
		}
		step := peak / limit
		for i, z := range row {
			if z > limit*step || z < -limit*step {
				sat++
			}
			switch name {
			case "INT8":
				out[i] = float32(math.RoundToEven(float64(z/step))) * step
			case "ScaledFP4":
				out[i] = floats.New4(z/step).Float32() * step
			case "ScaledFP8":
				out[i] = floats.New8(z/step).Float32() * step
			}
		}
	}
	return sat
}

// Measure the cost of a complete top-ten search with a fixed float32
// query. Query and stored row norms are reusable across batch calls.
func scan(x, q []float32) {
	bench.Run(func(b *bench.B) {
		topRows(b, x, q, "FP16", floats.NewFP16)
		topRows(b, x, q, "FP8", floats.NewFP8)
		topRows(b, x, q, "FP4", floats.NewFP4)
		topRows(b, x, q, "Q8", floats.NewQ8)
		topRows(b, x, q, "Q4", floats.NewQ4)
	}, bench.WithDryRun(), bench.WithSamples(11), bench.WithDuration(4*time.Millisecond), bench.WithSeed(42))
}

var winners [10]int

func topRows[V interface {
	floats.Vector
	Norm() float32
	Slice(int, int) V
}](b *bench.B, x, q []float32, name string, makeVector func(int, ...[]byte) V) {
	n := len(q)
	data := makeVector(len(x))
	data.Encode(x)
	rows := make([]V, len(x)/n)
	scores := make([]float32, len(rows))
	inv := make([]float32, len(rows))
	for i := range rows {
		row := data.Slice(i*n, (i+1)*n)
		rows[i] = row
		if norm := row.Norm(); norm > 0 {
			inv[i] = 1 / norm
		}
	}
	queryInv := float32(1 / math.Sqrt(dot(q, q)))
	b.Run("BatchTop10/"+name, func(int) {
		floats.DotBatch(scores, rows, q)
		for i := range scores {
			scores[i] *= inv[i] * queryInv
		}
		winners = topTen(scores)
	})
	b.Run("CosineBatchTop10/"+name, func(int) {
		floats.CosineBatch(scores, rows, q)
		winners = topTen(scores)
	})
	b.Run("CosineTop10/"+name, func(int) {
		for i, row := range rows {
			scores[i] = floats.Cosine(row, q)
		}
		winners = topTen(scores)
	})
}

// Input must contain at least ten scores. Treat NaNs as zero in place. Lower IDs win ties.
func topTen(scores []float32) (ids [10]int) {
	for i, v := range scores {
		if math.IsNaN(float64(v)) {
			scores[i] = 0
			v = 0
		}
		pos := min(i, len(ids))
		for pos > 0 && v > scores[ids[pos-1]] {
			if pos < len(ids) {
				ids[pos] = ids[pos-1]
			}
			pos--
		}
		if pos < len(ids) {
			ids[pos] = i
		}
	}
	return ids
}

// Compare both scoring APIs against the same exhaustive, uncompressed ranking.
func compare(x, q []float32, n int) {
	_, top := truth(x, q, n)
	fmt.Println("format,dims,rows,queries,cosine32_recall10,batch_recall10,changed_top10,max_score_delta")
	compareRows("FP16", x, q, n, top, floats.NewFP16, floats.SizeFP16(n))
	compareRows("Q4", x, q, n, top, floats.NewQ4, floats.SizeQ4(n))
	compareRows("Q8", x, q, n, top, floats.NewQ8, floats.SizeQ8(n))
}

func compareRows[V floats.Vector](name string, x, q []float32, n int, top []int, newV func(int, ...[]byte) V, size int) {
	count, queries := len(x)/n, len(q)/n
	raw := make([]byte, count*size+1)[1:]
	rows := make([]V, count)
	for i := range rows {
		rows[i] = newV(n, raw[i*size:])
		rows[i].Encode(x[i*n:][:n])
	}
	a, b := make([]float32, count), make([]float32, count)
	var before, after, changed int
	var delta float64
	for j := range queries {
		query := q[j*n:][:n]
		floats.CosineBatch(b, rows, query)
		for i, row := range rows {
			a[i] = floats.Cosine(row, query)
			if math.IsNaN(float64(a[i])) && math.IsNaN(float64(b[i])) {
				continue
			}
			delta = max(delta, math.Abs(float64(a[i])-float64(b[i])))
		}
		one, many := topTen(a), topTen(b)
		if one != many {
			changed++
		}
		for _, id := range top[j*100:][:10] {
			if slices.Contains(one[:], id) {
				before++
			}
			if slices.Contains(many[:], id) {
				after++
			}
		}
	}
	fmt.Printf("%s,%d,%d,%d,%.6f,%.6f,%d,%.9g\n", name, n, count, queries, float64(before)/float64(10*queries), float64(after)/float64(10*queries), changed, delta)
}

func main() {
	compareBatch := flag.Bool("compare", false, "compare batch and individual cosine recall on -input or the large Gaussian dataset")
	top := flag.Bool("scan", false, "time top-ten scans for the first held-out query in -input")
	large := flag.Bool("large", false, "32768 rows, 256 queries, normalized 1536-dimensional Gaussian vectors")
	input := flag.String("input", "", "file of row-major little-endian float32 values")
	dim := flag.Int("dims", 0, "dimensions per input row")
	queries := flag.Int("queries", 100, "hold out this many final input rows as queries")
	flag.Parse()
	if *top && *input == "" {
		log.Fatal("-scan requires -input")
	}
	if !*top && !*compareBatch {
		fmt.Println("dataset,dimensions,rows,queries,bytes_per_row,format,mse,relative_l2,cosine_loss,saturation,underflow,zero_rows,cosine_mae,recall_1,recall_10,recall_100,max_abs_error")
	}
	if *input != "" {
		raw, err := os.ReadFile(*input)
		if err != nil {
			log.Fatal(err)
		}
		x, q, err := split(raw, *dim, *queries)
		if err != nil {
			log.Fatal(err)
		}
		n := len(q) / *queries
		if *compareBatch {
			compare(x, q, n)
			return
		}
		if *top {
			scan(x, q[:n])
			return
		}
		measure("external", n, x, q)
		return
	}
	if *compareBatch {
		compare(dataset("gaussian", 1536, 32768, 42), dataset("gaussian", 1536, 256, 43), 1536)
		return
	}
	if *large {
		measure("gaussian", 1536, dataset("gaussian", 1536, 32768, 42), dataset("gaussian", 1536, 256, 43))
		return
	}
	for _, n := range []int{384, 768, 1536, 3072} {
		for _, k := range []string{"gaussian", "uniform", "sparse", "heavy", "outliers", "blocks", "global"} {
			measure(k, n, dataset(k, n, 1024, 42), dataset(k, n, 64, 43))
		}
	}
}
