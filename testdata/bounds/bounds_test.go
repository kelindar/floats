// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

//go:build linux || darwin

// Package bounds tests generated assembly with inaccessible guard pages.
// An overread, underread or write should fault even without a bounds checker.
package bounds_test

import (
	"math"
	"os"
	"testing"
	"unsafe"

	"github.com/kelindar/floats"
	"golang.org/x/sys/unix"
)

const limit = 8193

func guarded(t *testing.T, fill byte) []byte {
	t.Helper()
	page := os.Getpagesize()
	size := (4*limit + page - 1) / page * page
	mapping, err := unix.Mmap(-1, 0, size+2*page, unix.PROT_NONE, unix.MAP_ANON|unix.MAP_PRIVATE)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := unix.Munmap(mapping); err != nil {
			t.Error(err)
		}
	})
	data := mapping[page : page+size : page+size]
	if err := unix.Mprotect(data, unix.PROT_READ|unix.PROT_WRITE); err != nil {
		t.Fatal(err)
	}
	for i := range data {
		data[i] = fill
	}
	if err := unix.Mprotect(data, unix.PROT_READ); err != nil {
		t.Fatal(err)
	}
	return data
}

func TestGuardedDots(t *testing.T) {
	left, right := guarded(t, 0x22), guarded(t, 0xaa)
	query := guarded(t, 0)
	dst, half := make([]float32, limit), floats.NewFP16(limit)
	for _, end := range []bool{false, true} {
		// Place each slice flush against the left or right guard.
		take := func(data []byte, n int) []byte {
			if end {
				return data[len(data)-n:]
			}
			return data[:n:n]
		}
		for n := 1; n <= limit; n++ {
			a, b := take(left, (n+1)/2), take(right, (n+1)/2)
			x, y := floats.NewFP4(n, a), floats.NewFP4(n, b)
			q := unsafe.Slice((*float32)(unsafe.Pointer(&take(query, 4*n)[0])), n)
			if floats.Dot(x, y) != -float32(n) || floats.Dot(x, x) != float32(n) || floats.Dot(x, q) != 0 {
				t.Fatalf("FP4 length %d end=%t", n, end)
			}
			nonzero := unsafe.Slice((*float32)(unsafe.Pointer(&take(left, 4*n)[0])), n)
			if n <= 257 || n%128 == 0 || n >= limit-1 {
				checkKernels(t, x, q, nonzero, dst[:n], half[:n])
				checkKernels(t, floats.NewFP8(n, take(left, n)), q, nonzero, dst[:n], half[:n])
				checkKernels(t, floats.NewFP16(n, take(left, 2*n)), q, nonzero, dst[:n], half[:n])
				checkKernels(t, floats.FP32(nonzero), q, nonzero, dst[:n], half[:n])
				if floats.Cosine(x, y) != -1 {
					t.Fatalf("cosine at length %d", n)
				}
			}
			if n%floats.QBlockSize != 0 {
				continue
			}
			q4 := floats.NewQ4(n, take(left, floats.SizeQ4(n)))
			q8 := floats.NewQ8(n, take(left, floats.SizeQ8(n)))
			checkKernels(t, q4, q, nonzero, dst[:n], half[:n])
			checkKernels(t, q8, q, nonzero, dst[:n], half[:n])
			// The 0x22 payload represents negative Q4 and positive Q8 codes.
			d, _ := q8.DotNorm(q4)
			if q4.Quadrance(q8) != q8.Quadrance(q4) || x.Cosine(q4) != -1 || q8.Cosine(floats.NewFP16(n, take(left, 2*n))) != 1 || d >= 0 || q4.Dot(q8) != d || q4.Cosine(q8) != -1 {
				t.Fatalf("mixed Q length %d end=%t", n, end)
			}
		}
	}
}

func checkKernels[V interface {
	floats.Vector
	Equal(V) bool
}](t *testing.T, x V, q, nonzero, dst []float32, half floats.FP16) {
	var scores [4]float32
	floats.DotBatch(scores[:], []V{x, x, x, x}, q)
	x.Axpy(dst, 1)
	x.Normalize(dst)
	dot, norm := floats.DotNorm(x, q)
	// The guard pages contain a repeated value and the query is zero.
	value := float64(x.At(0))
	want := float32(value * value * float64(len(q)))
	if floats.Quadrance(x, q) != want || dot != 0 || norm <= 0 || !math.IsNaN(float64(floats.Cosine(x, q))) {
		t.Fatalf("%T search length %d", x, len(q))
	}
	floats.Convert(half, x)
	if scores != [4]float32{} || !x.Equal(x) || floats.Dot(x, x) < 0 {
		t.Fatalf("%T length %d", x, len(q))
	}
	// Force both direct and prepared query loads up to the guard page.
	q = nonzero
	var rows [33]V
	var out [33]float32
	for i := range rows {
		rows[i] = x
	}
	for _, n := range []int{3, len(rows)} {
		floats.CosineBatch(out[:n], rows[:n], q)
		if math.Abs(float64(out[n-1]-floats.Cosine(x, q))) > 2e-6 || math.IsNaN(float64(out[n-1])) {
			t.Fatalf("%T batch length %d", x, len(q))
		}
	}
}

// End both views at inaccessible pages to check the masked and overlapping
// loads and stores in the half converters for every tail length.
func TestGuardedHalfConversion(t *testing.T) {
	raw, buf := guarded(t, 0), guarded(t, 0)
	for _, b := range [][]byte{raw, buf} {
		if err := unix.Mprotect(b, unix.PROT_READ|unix.PROT_WRITE); err != nil {
			t.Fatal(err)
		}
	}
	for n := 1; n <= 129; n++ {
		x := floats.NewFP16(n, raw[len(raw)-2*n:])
		q := unsafe.Slice((*float32)(unsafe.Pointer(&buf[len(buf)-4*n])), n)
		for i := range q {
			q[i] = float32(i + 1)
		}
		x.Encode(q)
		clear(q)
		x.Decode(q)
		for i, v := range q {
			if v != float32(i+1) {
				t.Fatalf("length %d at %d got %g", n, i, v)
			}
		}
	}
}
