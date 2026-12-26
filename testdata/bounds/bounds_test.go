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
	scale, query := guarded(t, 127), guarded(t, 0)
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
			if x.Dot(y) != -float32(n) || x.Dot(x) != float32(n) || x.Dot32(q) != 0 {
				t.Fatalf("FP4 length %d end=%t", n, end)
			}
			if n <= 257 || n%128 == 0 || n >= limit-1 {
				checkKernels(t, x, q, dst[:n], half[:n])
				checkKernels(t, floats.NewLMFP4(n, take(left, floats.SizeLMFP4(n))), q, dst[:n], half[:n])
				checkKernels(t, floats.NewLMFP8(n, take(left, floats.SizeLMFP8(n))), q, dst[:n], half[:n])
				checkKernels(t, floats.NewFP8(n, take(left, n)), q, dst[:n], half[:n])
				checkKernels(t, floats.NewFP16(n, take(left, 2*n)), q, dst[:n], half[:n])
				if x.Cosine(y) != -1 {
					t.Fatalf("cosine at length %d", n)
				}
			}
			if n%floats.MXBlockSize != 0 {
				continue
			}
			blocks := n / floats.MXBlockSize
			scales := unsafe.Slice((*floats.E8M0)(unsafe.Pointer(&take(scale, blocks)[0])), blocks)
			u, v := floats.MXFP4{Data: a, Scales: scales}, floats.MXFP4{Data: b, Scales: scales}
			if u.Dot(v) != -float32(n) || u.Dot(u) != float32(n) || u.Dot32(q) != 0 {
				t.Fatalf("MXFP4 length %d end=%t", n, end)
			}
			m, o := floats.MXFP8{Data: take(left, n), Scales: scales}, floats.MXFP8{Data: take(right, n), Scales: scales}
			checkKernels(t, u, q, dst[:n], half[:n])
			checkKernels(t, m, q, dst[:n], half[:n])
			want := float32(n) * floats.Float8(0x22).Float32() * floats.Float8(0xaa).Float32()
			if m.Dot(o) != want || m.Dot32(q) != 0 {
				t.Fatalf("MXFP8 length %d end=%t", n, end)
			}
		}
	}
}

func checkKernels[V interface {
	floats.Vector
	DotNorm32([]float32) (float32, float32)
	Cosine32([]float32) float32
	Equal(V) bool
	Normalize([]float32)
	Dot(V) float32
}](t *testing.T, x V, q, dst []float32, half floats.FP16) {
	var scores [4]float32
	floats.DotBatch(scores[:], []V{x, x, x, x}, q)
	x.Axpy(dst, 1)
	x.Normalize(dst)
	dot, norm := x.DotNorm32(q)
	if dot != 0 || norm <= 0 || !math.IsNaN(float64(x.Cosine32(q))) {
		t.Fatalf("%T search length %d", x, len(q))
	}
	floats.Convert(half, x)
	if scores != [4]float32{} || !x.Equal(x) || x.Dot(x) < 0 {
		t.Fatalf("%T length %d", x, len(q))
	}
}
