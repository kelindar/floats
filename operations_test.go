package floats

import (
	"math"
	"math/rand/v2"
	"strconv"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func checkRows[V Vector](t *testing.T, newVector func(int, ...[]byte) V, n int) {
	r := rand.New(rand.NewPCG(9, 11))
	rows := make([]V, 9)
	q, src := make([]float32, n), make([]float32, n)
	for i := range q {
		q[i] = float32(r.NormFloat64())
	}
	for i := range rows {
		rows[i] = newVector(n)
		for j := range src {
			src[j] = float32(r.NormFloat64())
		}
		rows[i].Encode(src)
	}
	out := make([]float32, len(rows)+1)
	out[len(rows)] = 123
	DotBatch(out, rows, q)
	for i, row := range rows {
		assert.Equal(t, row.Dot32(q), out[i])
	}
	assert.Equal(t, float32(123), out[len(rows)])
	assert.Zero(t, testing.AllocsPerRun(5, func() { DotBatch(out, rows, q) }))

	x := rows[0]
	dst := make([]float32, n+1)
	dst[n] = 112
	for _, a := range []float32{0, -1.5, .123456, math.SmallestNonzeroFloat32, math.MaxFloat32, float32(math.Inf(1)), float32(math.NaN())} {
		copy(dst, q)
		x.Axpy(dst[:n], a)
		for i := range q {
			want := q[i] + float32(a*x.At(i))
			if math.IsNaN(float64(want)) {
				require.True(t, math.IsNaN(float64(dst[i])))
			} else if math.Float32bits(want) != math.Float32bits(dst[i]) {
				t.Fatalf("%T n=%d index=%d factor=%g got %g want %g", x, n, i, a, dst[i], want)
			}
		}
		assert.Equal(t, float32(112), dst[n])
	}
	assert.Zero(t, testing.AllocsPerRun(5, func() { x.Axpy(dst[:n], 2) }))
	before := append([]float32{}, dst...)
	assert.Panics(t, func() { x.Axpy(dst, 1) })
	for i := range dst {
		assert.Equal(t, math.Float32bits(before[i]), math.Float32bits(dst[i]))
	}
}

func TestAxpy(t *testing.T) {
	for _, n := range []int{0, 1, 7, 8, 9, 15, 16, 24, 31, 32, 33, 64, 96, 256, 513, 4096} {
		t.Run(strconv.Itoa(n), func(t *testing.T) {
			checkRows(t, NewFP4, n)
			checkRows(t, NewFP8, n)
			checkRows(t, NewFP16, n)
			if n%32 == 0 {
				checkRows(t, NewMXFP4, n)
				checkRows(t, NewMXFP8, n)
			}
		})
	}
	x := NewMXFP8(96)
	copy(x.Scales, []E8M0{0, 254, 255})
	for i := range x.Data {
		x.Data[i] = 0x7e
	}
	dst := make([]float32, 96)
	x.Axpy(dst, .25)
	assert.Equal(t, x.At(0)*.25, dst[0])
	assert.True(t, math.IsInf(float64(dst[32]), 1))
	assert.True(t, math.IsNaN(float64(dst[64])))
}

func TestDotBatch(t *testing.T) {
	rows := []FP4{NewFP4(32), NewFP4(32), NewFP4(32), NewFP4(32)}
	q := make([]float32, 32)
	rows[0].Set(0, 6)
	rows[0].Set(1, -6)
	q[0], q[1] = math.MaxFloat32, math.MaxFloat32
	dst := []float32{1, 2, 3, 4}
	assert.Panics(t, func() { DotBatch(dst[:3], rows, q) })
	assert.Panics(t, func() { DotBatch(dst, append(rows[:3:3], NewFP4(7)), q) })
	assert.Equal(t, []float32{1, 2, 3, 4}, dst)
	DotBatch(dst, rows, q)
	assert.Equal(t, []float32{0, 0, 0, 0}, dst)
	q[5] = float32(math.NaN())
	DotBatch(dst, rows, q)
	for _, v := range dst {
		assert.True(t, math.IsNaN(float64(v)))
	}
}

func TestBatchSpecial(t *testing.T) {
	q := make([]float32, 64)
	for i := range q {
		q[i] = 1
	}
	rows := make([]MXFP8, 4)
	for i := range rows {
		rows[i] = NewMXFP8(len(q))
		rows[i].Encode(q)
	}
	rows[1].Scales[0] = 255
	rows[3].Data[63] = 0xff
	var out [4]float32
	DotBatch(out[:], rows, q)
	assert.Equal(t, float32(64), out[0])
	assert.True(t, math.IsNaN(float64(out[1])))
	assert.Equal(t, float32(64), out[2])
	assert.True(t, math.IsNaN(float64(out[3])))
}

func checkFormat[D interface {
	Vector
	EqualBits(D) bool
}, S Vector](t *testing.T, makeDst func(int, ...[]byte) D, src S) {
	dst, want := makeDst(src.Len()), makeDst(src.Len())
	buf := make([]float32, src.Len())
	src.Decode(buf)
	want.Encode(buf)
	Convert(dst, src)
	assert.True(t, dst.EqualBits(want), "%T from %T", dst, src)
	assert.Zero(t, testing.AllocsPerRun(10, func() { Convert(dst, src) }))
}

func checkSource[S Vector](t *testing.T, src S) {
	data := make([]float32, src.Len())
	for i := range data {
		data[i] = float32(i%53-26) * .13
	}
	src.Encode(data)
	checkFormat(t, NewFP4, src)
	checkFormat(t, NewFP8, src)
	checkFormat(t, NewFP16, src)
	if _, ok := any(src).(LMFP4); !ok {
		checkFormat(t, NewLMFP4, src)
	}
	if _, ok := any(src).(LMFP8); !ok {
		checkFormat(t, NewLMFP8, src)
	}
	if src.Len()%32 == 0 {
		checkFormat(t, NewMXFP4, src)
		checkFormat(t, NewMXFP8, src)
	}
}

func TestConvert(t *testing.T) {
	for _, n := range []int{0, 33, 288, 513, 4096} {
		checkSource(t, NewFP4(n))
		checkSource(t, NewFP8(n))
		checkSource(t, NewFP16(n))
		checkSource(t, NewLMFP4(n))
		checkSource(t, NewLMFP8(n))
		if n%32 == 0 {
			checkSource(t, NewMXFP4(n))
			checkSource(t, NewMXFP8(n))
		}
	}
	src := FP16{0x7c01, 0x8000}
	dst := NewFP16(2)
	Convert(dst, src)
	assert.Equal(t, src, dst)
	assert.Panics(t, func() { Convert(dst, NewFP4(1)) })
	assert.Equal(t, src, dst)
}

func TestPackedCosine(t *testing.T) {
	r := rand.New(rand.NewPCG(51, 71))
	for _, n := range []int{0, 1, 31, 32, 128, 129, 2048, 2080, 4096, 1<<23 + 33} {
		x, y := NewFP4(n), NewFP4(n)
		for i := range x.data {
			x.data[i] = byte(r.Uint32())
			y.data[i] = byte(r.Uint32())
		}
		var xy, xx, yy float64
		for i := range n {
			a, b := float64(x.At(i)), float64(y.At(i))
			xy += a * b
			xx += a * a
			yy += b * b
		}
		if xx*yy == 0 {
			assert.True(t, math.IsNaN(float64(x.Cosine(y))))
		} else {
			assert.Equal(t, similarity(xy, xx, yy), x.Cosine(y))
		}
	}
}

func FuzzOperations(f *testing.F) {
	f.Add([]byte{0x7f, 0xff, 0, 0x80, 0x38}, uint32(0x3f800000))
	f.Add([]byte{0x7c, 1, 0, 254, 0xab, 0x02}, uint32(0x7f7fffff))
	f.Fuzz(func(t *testing.T, data []byte, bits uint32) {
		if len(data) == 0 {
			return
		}
		const n = 64
		a, b, c, d, e := NewFP4(n), NewFP8(n), NewFP16(n), NewMXFP4(n), NewMXFP8(n)
		for _, buf := range [][]byte{a.Bytes(), b.Bytes(), c.Bytes(), d.Data, e.Data} {
			for i := range buf {
				buf[i] = data[i%len(data)]
			}
		}
		d.Scales[0], d.Scales[1] = E8M0(data[0]), E8M0(data[len(data)-1])
		copy(e.Scales, d.Scales)
		alpha := math.Float32frombits(bits)
		fuzzRow(t, a, alpha)
		fuzzRow(t, b, alpha)
		fuzzRow(t, c, alpha)
		fuzzRow(t, d, alpha)
		fuzzRow(t, e, alpha)
	})
}

func fuzzRow[V Vector](t *testing.T, x V, alpha float32) {
	n := x.Len()
	q, dst := make([]float32, n), make([]float32, n)
	for i := range q {
		q[i] = float32(i-16) * alpha
	}
	copy(dst, q)
	x.Axpy(dst, alpha)
	same := func(got, want float32) bool {
		return math.Float32bits(got) == math.Float32bits(want) || math.IsNaN(float64(got)) && math.IsNaN(float64(want))
	}
	for i := range dst {
		if !same(dst[i], q[i]+float32(alpha*x.At(i))) {
			t.Fatalf("%T Axpy lane %d", x, i)
		}
	}
	var scores [4]float32
	DotBatch(scores[:], []V{x, x, x, x}, q)
	want := x.Dot32(q)
	for _, v := range scores {
		require.True(t, same(v, want), "%T batch %v want %v", x, v, want)
	}
	x.Decode(q)
	fuzzConvert(t, x, NewFP4(n), q)
	fuzzConvert(t, x, NewFP8(n), q)
	fuzzConvert(t, x, NewFP16(n), q)
	fuzzConvert(t, x, NewMXFP4(n), q)
	fuzzConvert(t, x, NewMXFP8(n), q)
}

func fuzzConvert[S Vector, D interface {
	Vector
	EqualBits(D) bool
	Clone() D
}](t *testing.T, x S, dst D, q []float32) {
	want := dst.Clone()
	if y, ok := any(x).(D); ok {
		want = y
	} else {
		want.Encode(q)
	}
	Convert(dst, x)
	require.True(t, dst.EqualBits(want), "%T to %T got %v want %v", x, dst, dst, want)
}

func TestHalfPacking(t *testing.T) {
	src := NewFP16(1 << 16)
	for i := range src {
		src[i] = FromBits16(uint16(i))
	}
	checkFormat(t, NewFP4, src)
}
