// Command search measures hot vector operations and sequential search scans.
package main

import (
	"encoding/gob"
	"flag"
	"fmt"
	"io"
	"log"
	"math/rand/v2"
	"os"
	"slices"
	"time"

	"github.com/kelindar/bench"
	"github.com/kelindar/floats"
)

type vector[V any] interface {
	floats.Vector
	Slice(int, int) V
	Norm() float32
	Dot(V) float32
	Cosine(V) float32
	DistanceSquared(V) float32
}

var (
	lm           = flag.Bool("lm", false, "compare all seven formats, including Norm and batch scans")
	mx           = flag.Bool("mx", false, "only MX formats, including Norm and timing quartiles")
	samples      = flag.Int("samples", 7, "samples per hot operation")
	scans        = flag.Int("scans", 3, "samples per sequential scan")
	mib          = flag.Int("mib", 64, "minimum encoded MiB per sequential scan")
	csv          = flag.String("csv", "search.csv", "output file")
	sink, second float32
)

type measurement struct {
	name        string
	rows, bytes int
}

func main() {
	flag.Parse()
	if *samples < 2 || *scans < 2 || *mib < 1 {
		log.Fatal("need at least two samples, two scans and a positive dataset size")
	}
	dir, err := os.MkdirTemp("", "floats-search-")
	if err != nil {
		log.Fatal(err)
	}
	defer os.RemoveAll(dir)
	out, err := os.Create(*csv)
	if err != nil {
		log.Fatal(err)
	}
	defer out.Close()
	header := "case,rows,bytes_per_vector,ns_per_vector,vectors_per_second,GB_per_second,allocs_per_op"
	if *mx || *lm {
		header += ",q1_ns_per_vector,q3_ns_per_vector"
	}
	fmt.Fprintln(out, header)
	for _, scan := range []bool{false, true} {
		count := *samples
		if scan {
			count = *scans
		}
		file := dir + "/results.gob"
		var cases []measurement
		bench.Run(func(b *bench.B) {
			for _, n := range []int{384, 768, 1536, 3072} {
				add := func(m []measurement) { cases = append(cases, m...) }

				if *lm {
					add(lmCases(b, scan, n))
				}
				if !*mx {
					// Keep the same harness compilable against the one-argument
					// constructors in the historical baseline and the variadic API.
					add(run(b, scan, n, "FP4", func(n int) floats.FP4 { return floats.NewFP4(n) }, n/2))
					add(run(b, scan, n, "FP8", func(n int) floats.FP8 { return floats.NewFP8(n) }, n))
					add(run(b, scan, n, "FP16", func(n int) floats.FP16 { return floats.NewFP16(n) }, n*2))
				}
				add(run(b, scan, n, "MXFP4", func(n int) floats.MXFP4 { return floats.NewMXFP4(n) }, n/2+n/floats.MXBlockSize))
				add(run(b, scan, n, "MXFP8", func(n int) floats.MXFP8 { return floats.NewMXFP8(n) }, n+n/floats.MXBlockSize))
			}
		}, bench.WithFile(file), bench.WithSamples(count), bench.WithDuration(4*time.Millisecond), bench.WithSeed(42))
		if err := report(out, file, cases, *mx || *lm); err != nil {
			log.Fatal(err)
		}
	}
}

func run[V vector[V]](b *bench.B, scan bool, n int, name string, newVector func(int) V, size int, borrow ...func(int, []byte) V) []measurement {
	r := rand.New(rand.NewPCG(11, 12))
	src, q := make([]float32, n), make([]float32, n)
	for i := range q {
		src[i] = float32(r.NormFloat64())
		q[i] = float32(r.NormFloat64())
	}
	var cases []measurement
	record := func(op string, rows, bytes int) string {
		key := fmt.Sprintf("%s/%s/%d", op, name, n)
		cases = append(cases, measurement{key, rows, bytes})
		return key
	}
	if !scan {
		x, y := newVector(n), newVector(n)
		x.Encode(src)
		y.Encode(q)
		dst := make([]float32, n)
		// Amortize the benchmark timer across short calls.
		hot := func(op string, bytes int, f func()) {
			b.RunN(record(op, 1, bytes), func(int) int {
				for range 128 {
					f()
				}
				return 128
			})
		}
		mixed := size + 4*n
		hot("Encode", mixed, func() { x.Encode(src) })
		hot("Decode", mixed, func() { x.Decode(dst) })
		if *mx || *lm {
			hot("Norm", size, func() { sink = x.Norm() })
		}
		hot("Dot", 2*size, func() { sink = x.Dot(y) })
		hot("Dot32", mixed, func() { sink = x.Dot32(q) })
		hot("DotNorm32", mixed, func() { sink, second = dotNorm(x, q) })
		hot("Cosine32", mixed, func() { sink = cosine(x, q) })
		hot("Cosine", 2*size, func() { sink = x.Cosine(y) })
		hot("DistanceSquared", 2*size, func() { sink = x.DistanceSquared(y) })
		return cases
	}
	count := ((*mib << 20) + size - 1) / size
	var data V
	var raw []byte
	if len(borrow) == 0 {
		data = newVector(count * n)
	} else {
		raw = make([]byte, count*size)
	}
	rows := make([]V, count)
	// Reuse 64 input patterns, never encoded storage.
	patterns := make([]float32, 64*n)
	for i := range patterns {
		patterns[i] = float32(r.NormFloat64())
	}
	for i := range rows {
		if raw == nil {
			rows[i] = data.Slice(i*n, (i+1)*n)
		} else {
			rows[i] = borrow[0](n, raw[i*size:])
		}
		rows[i].Encode(patterns[i%64*n:][:n])
	}
	if *lm {
		scores := make([]float32, count)
		b.Run(record("DotBatch", count, size), func(int) { batch(scores, rows, q) })
	}
	b.Run(record("ScanDot32", count, size), func(int) {
		var sum float32
		for _, x := range rows {
			sum += x.Dot32(q)
		}
		sink = sum
	})
	b.Run(record("ScanDotNorm32", count, size), func(int) {
		var sum, norm float32
		for _, x := range rows {
			d, s := dotNorm(x, q)
			sum += d
			norm += s
		}
		sink, second = sum, norm
	})
	b.Run(record("ScanCosine32", count, size), func(int) {
		var sum float32
		for _, x := range rows {
			sum += cosine(x, q)
		}
		sink = sum
	})
	return cases
}

func report(out io.Writer, file string, cases []measurement, quartiles bool) error {
	in, err := os.Open(file)
	if err != nil {
		return err
	}
	defer in.Close()
	var results map[string]bench.Result
	if err := gob.NewDecoder(in).Decode(&results); err != nil {
		return err
	}
	for _, c := range cases {
		r := results[c.name]
		if len(r.Samples) == 0 || len(r.Allocs) == 0 {
			return fmt.Errorf("missing result for %s", c.name)
		}
		ns := median(r.Samples) / float64(c.rows)
		row := fmt.Sprintf("%s,%d,%d,%.3f,%.0f,%.3f,%g", c.name, c.rows, c.bytes, ns, 1e9/ns, float64(c.bytes)/ns, median(r.Allocs))
		if quartiles {
			// median sorted the samples. Use nearest-rank quartiles.
			n := len(r.Samples)
			row += fmt.Sprintf(",%.3f,%.3f", r.Samples[(n-1)/4]/float64(c.rows), r.Samples[(3*n-1)/4]/float64(c.rows))
		}
		if _, err := fmt.Fprintln(out, row); err != nil {
			return err
		}
	}
	return nil
}

func median(s []float64) float64 {
	slices.Sort(s)
	return (s[(len(s)-1)/2] + s[len(s)/2]) / 2
}
