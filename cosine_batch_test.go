// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

package floats

import (
	"encoding/binary"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestCosineBatch(t *testing.T) {
	checkCosineBatch(t, NewFP4, SizeFP4, 1)
	checkCosineBatch(t, NewFP8, SizeFP8, 1)
	checkCosineBatch(t, NewFP16, SizeFP16, 1)
	checkCosineBatch(t, NewFP32, SizeFP32, 1)
	checkCosineBatch(t, NewQ4, SizeQ4, 32)
	checkCosineBatch(t, NewQ8, SizeQ8, 32)
}

func checkCosineBatch[V Vector](t *testing.T, newV func(int, ...[]byte) V, size func(int) int, step int) {
	r := rand.New(rand.NewPCG(733, 541))
	var rows []V
	CosineBatch(nil, rows, []float32{1})
	check := func(got, want float32) {
		t.Helper()
		if math.IsNaN(float64(want)) {
			require.True(t, math.IsNaN(float64(got)))
			return
		}
		if !(got >= -1 && got <= 1) || math.Abs(float64(got-want)) > 2e-6 {
			t.Fatalf("%T: got %g, want %g", rows, got, want)
		}
	}
	for _, n := range []int{0, step, 32, 64, 96, 128, 256, 384, 512, 544, 768, 1024, 1536, 2048, 3072, 3104, 4096, 4128, 33 * step} {
		q := make([]float32, n+1)[1:]
		for j := range q {
			q[j] = float32(r.NormFloat64())
		}
		rows = make([]V, 35)
		src := make([]float32, n)
		saved := make([][]byte, len(rows))
		for i := range rows {
			raw := make([]byte, size(n)+9)[1+i%7:]
			x := newV(n, raw)
			for j, v := range q {
				switch i {
				case 0:
					src[j] = 0
				case 1:
					src[j] = v
				case 2:
					src[j] = -v
				case 3:
					src[j] = math.Nextafter32(v, 0)
				default:
					src[j] = float32(r.NormFloat64())
				}
			}
			x.Encode(src)
			if step == 32 && n > 0 && i == 4 {
				binary.LittleEndian.PutUint16(raw, 0xc000)
				raw[2] = 128
			}
			rows[i] = x
			saved[i] = slices.Clone(x.Bytes())
		}
		orig := slices.Clone(q)
		dst := make([]float32, len(rows)+2)[1:]
		for _, count := range []int{1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 33, 35} {
			dst[count] = 123
			CosineBatch(dst, rows[:count], q)
			require.Equal(t, float32(123), dst[count])
			for i, x := range rows[:count] {
				check(dst[i], Cosine(x, q))
			}
		}
		for i, x := range rows {
			var xy, xx, yy float64
			for j, v := range q {
				a, b := float64(x.At(j)), float64(v)
				xy += a * b
				xx += a * a
				yy += b * b
			}
			check(dst[i], float32(xy/math.Sqrt(xx*yy)))
			d, s := DotNorm(x, q)
			check(dst[i], float32(float64(d)/math.Sqrt(float64(s)*yy)))
			require.Equal(t, saved[i], x.Bytes())
		}
		require.Equal(t, orig, q)
		if n == 384 || n == 512 || n == 544 || n == 768 {
			require.Zero(t, testing.AllocsPerRun(10, func() { CosineBatch(dst, rows, q) }))
			require.Zero(t, testing.AllocsPerRun(10, func() { DotBatch(dst, rows, q) }))
		}
	}
	dst := []float32{7, 8, 9}
	q := make([]float32, 32)
	require.Panics(t, func() { CosineBatch(dst[:1], []V{newV(32), newV(32)}, q) })
	require.Panics(t, func() { CosineBatch(dst, []V{newV(32), newV(0)}, q) })
	require.Equal(t, []float32{7, 8, 9}, dst)
	rows = make([]V, 33)
	for i := range rows {
		rows[i] = newV(32)
		q[0] = 1
		rows[i].Encode(q)
	}
	dst = make([]float32, len(rows))
	for _, v := range []float32{0, math.SmallestNonzeroFloat32, -math.MaxFloat32, 1, -1, float32(math.Inf(1)), float32(math.NaN())} {
		q[0] = v
		CosineBatch(dst, rows, q)
		for i, x := range rows {
			check(dst[i], Cosine(x, q))
		}
	}
	q[0] = float32(math.NaN())
	rows[1].Encode(q)
	if step == QBlockSize {
		for i, bits := range []uint16{0x7c00, 0xfc00, 0x7e00, 1, 0xfbff} {
			binary.LittleEndian.PutUint16(rows[i+2].Bytes(), bits)
		}
	}
	q[0] = 1
	CosineBatch(dst, rows, q)
	for i, x := range rows {
		check(dst[i], Cosine(x, q))
	}
}

// Every byte exercises a pair of split-half Q4 codes. In particular,
// two -8 codes produce a sum of squares of 128, outside signed int8.
func TestQ4Pairs(t *testing.T) {
	var rows [256]Q4
	var scores [256]float32
	var query [32]float32
	query[0], query[16] = 3, -4
	for i := range rows {
		x := NewQ4(32)
		rows[i] = x
		raw := x.Bytes()
		binary.LittleEndian.PutUint16(raw, 0xbc00) // -1
		for j := range raw[2:] {
			raw[2+j] = byte(i)
		}
	}
	CosineBatch(scores[:], rows[:], query[:])
	for i, x := range rows {
		a, b := float64(8-i%16), float64(8-i/16)
		dot, norm := DotNorm(x, query[:])
		wantDot, wantNorm := 3*a-4*b, 16*(a*a+b*b)
		require.Equal(t, float32(wantDot), dot)
		require.Equal(t, float32(wantNorm), norm)
		if wantNorm == 0 {
			require.True(t, math.IsNaN(float64(scores[i])))
			continue
		}
		require.InDelta(t, wantDot/(5*math.Sqrt(wantNorm)), scores[i], 1e-7)
	}
}

func TestBatchLayout(t *testing.T) {
	checkBatchLayout(t, NewQ4, SizeQ4)
	checkBatchLayout(t, NewQ8, SizeQ8)
}

// Compare adjacent and scattered scans across every four-block remainder.
// Score each vector in the same position relative to the first row, which
// computes the query norm separately.
func checkBatchLayout[V Vector](t *testing.T, newV func(int, ...[]byte) V, size func(int) int) {
	r := rand.New(rand.NewPCG(13, 37))
	const count = 67
	for _, blocks := range []int{16, 17, 24, 25, 26, 27, 32, 33, 128, 129} {
		n := blocks * QBlockSize
		stride := size(n)
		raw := make([]byte, count*stride+1)[1:]
		rows := make([]V, count)
		query, src := make([]float32, n), make([]float32, n)
		for i := range query {
			query[i] = float32(r.NormFloat64())
		}
		for i := range rows {
			rows[i] = newV(n, raw[i*stride:])
			for j := range src {
				src[j] = float32(r.NormFloat64())
			}
			rows[i].Encode(src)
		}
		scores := make([]float32, count)
		CosineBatch(scores, rows, query)
		for i, x := range rows {
			require.InDelta(t, Cosine(x, query), scores[i], 2e-6)
		}
		slices.Reverse(rows[1:])
		slices.Reverse(scores[1:])
		got := make([]float32, count)
		CosineBatch(got, rows, query)
		require.Equal(t, scores, got)

		DotBatch(scores, rows, query)
		for i, x := range rows {
			require.InDelta(t, Dot(x, query), scores[i], 1e-5)
		}
		slices.Reverse(rows)
		slices.Reverse(scores)
		DotBatch(got, rows, query)
		require.Equal(t, scores, got)

		// Zero scales at either end with nonzero payloads and an
		// interior zero block. Keep one row entirely zero.
		width := size(QBlockSize)
		for i, x := range rows {
			for j := range blocks {
				if i == 1 || j == 2 || j == (i%2)*(blocks-1) {
					binary.LittleEndian.PutUint16(x.Bytes()[j*width:], uint16(j%2)<<15)
				}
			}
		}
		CosineBatch(got, rows, query)
		for i, x := range rows {
			if i == 1 {
				require.True(t, math.IsNaN(float64(got[i])))
				continue
			}
			require.InDelta(t, Cosine(x, query), got[i], 2e-6)
		}
	}
}

// Exercise both sides of the FP16 query norm guard, including queries
// whose only contribution to the dot product comes from a tiny lane.
func TestHalfCosineRange(t *testing.T) {
	for _, n := range []int{7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 768, 784, 799, 3072} {
		x := NewFP16(n, make([]byte, SizeFP16(n)+1)[1:])
		x.Set(n-1, 0x1p-24)
		rows := []FP16{x, x, x}
		q := make([]float32, n)
		var dst [3]float32
		for _, v := range []float32{math.SmallestNonzeroFloat32, 0x1p-61, 0x1p-60, math.Nextafter32(0x1p-15, 0), 0x1p-15, 1, 0x1p30, math.Nextafter32(0x1p30, math.MaxFloat32), math.MaxFloat32} {
			q[n-1] = -v
			CosineBatch(dst[:], rows, q)
			for _, score := range dst {
				require.InDelta(t, -1, score, 2e-6)
			}
		}
		q[0], q[n-1] = 1, math.SmallestNonzeroFloat32
		CosineBatch(dst[:], rows, q)
		for _, score := range dst {
			require.Equal(t, q[n-1], score)
		}
	}
}

func TestQ8SparseBatch(t *testing.T) {
	const n = 768
	q := make([]float32, n)
	src := make([]float32, n)
	for i := range q {
		q[i] = float32(i%17 - 8)
		src[i] = math.Float32frombits(uint32(i%2) << 31)
	}
	raw := make([]byte, SizeQ8(n)+1)[1:]
	for i := range raw {
		raw[i] = 0xff
	}
	zero := NewQ8(src, raw)
	require.Equal(t, make([]byte, len(raw)), raw)
	rows := make([]Q8, 33)
	for i := range rows {
		x := zero.Clone()
		// Negative zero still cancels a borrowed payload of -128 codes.
		binary.LittleEndian.PutUint16(x.Bytes(), 0x8000)
		x.Bytes()[2] = 128
		if i != 0 {
			block := x.Bytes()[34*(1+i%23):]
			binary.LittleEndian.PutUint16(block, 0xbc00)
			block[2+i%32] = 128
		}
		rows[i] = x
	}
	binary.LittleEndian.PutUint16(rows[2].Bytes()[34:], 0x7c00)
	binary.LittleEndian.PutUint16(rows[3].Bytes()[34:], 0x7e00)
	got := make([]float32, len(rows))
	for _, count := range []int{8, 16, 33} {
		CosineBatch(got, rows[:count], q)
		for i, row := range rows[:count] {
			want := Cosine(row, q)
			if math.IsNaN(float64(want)) {
				require.True(t, math.IsNaN(float64(got[i])))
			} else {
				require.InDelta(t, want, got[i], 1e-7)
			}
		}
	}
}
