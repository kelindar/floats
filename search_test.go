package floats

import (
	"math"
	"math/rand/v2"
	"runtime"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestSearch(t *testing.T) {
	for _, n := range []int{0, 1, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 96, 384, 768, 1536, 3072, 3073} {
		checkSearch(t, NewFP4(n))
		checkSearch(t, NewFP8(n))
		checkSearch(t, NewFP16(n))
		if n%32 == 0 {
			checkSearch(t, NewMXFP4(n))
			checkSearch(t, NewMXFP8(n))
		}
	}
}

func checkSearch[V Vector](t *testing.T, x V) {
	t.Helper()
	n := x.Len()
	q := make([]float32, n+1)[1:]
	src := make([]float32, n)
	assert.Panics(t, func() { x.DotNorm32(make([]float32, n+1)) })
	assert.Panics(t, func() { x.Cosine32(make([]float32, n+1)) })
	d, s := x.DotNorm32(q)
	assert.Zero(t, d)
	assert.Zero(t, s)
	assert.True(t, math.IsNaN(float64(x.Cosine32(q))))
	assert.Zero(t, testing.AllocsPerRun(5, func() { x.DotNorm32(q); x.Cosine32(q) }))
	if n == 0 {
		return
	}
	r := rand.New(rand.NewPCG(31, uint64(n)))
	var maxDot, maxNorm, maxCos float64
	for trial := range 12 {
		for i := range src {
			src[i] = float32(r.NormFloat64())
			q[i] = float32(r.NormFloat64())
		}
		x.Encode(src)
		if trial == 0 {
			x.Decode(q)
		}
		var xy, xx, yy float64
		for i := range q {
			a, b := float64(x.At(i)), float64(q[i])
			xy += a * b
			xx += a * a
			yy += b * b
		}
		dot, norm := x.DotNorm32(q)
		cos := x.Cosine32(q)
		if xx*yy == 0 {
			require.True(t, math.IsNaN(float64(cos)))
			continue
		}
		length := math.Sqrt(xx * yy)
		maxDot = max(maxDot, math.Abs(float64(dot)-xy)/length)
		maxNorm = max(maxNorm, math.Abs(float64(norm)-xx)/xx)
		maxCos = max(maxCos, math.Abs(float64(cos)-xy/length))
	}
	require.Less(t, max(maxDot, maxNorm, maxCos), 2e-6, "%T len=%d", x, n)
	if n >= 384 && n%32 == 0 {
		t.Logf("%T n=%d max normalized dot %.3g relative norm2 %.3g absolute cosine %.3g", x, n, maxDot, maxNorm, maxCos)
	}
}

func TestSearchExtremes(t *testing.T) {
	for _, n := range []int{32, 64, 96} {
		checkQueries(t, NewFP4(n))
		checkQueries(t, NewFP8(n))
		checkQueries(t, NewFP16(n))
		checkQueries(t, NewMXFP4(n))
		checkQueries(t, NewMXFP8(n))
	}
	var q [64]float32
	q[31] = 1
	a, b := NewMXFP4(64), NewMXFP8(64)
	a.Data[15], b.Data[31] = 0x70, 126
	for _, s := range []E8M0{0, 254, 255} {
		a.Scales[0], b.Scales[0] = s, s
		checkScaledSearch(t, a, q[:], 6, s)
		checkScaledSearch(t, b, q[:], 448, s)
	}
	x, y := NewFP8(64), NewFP16(64)
	x[63], y[63] = 0xff, 0x7c01
	checkNaNSearch(t, x, q[:])
	checkNaNSearch(t, y, q[:])
	b.Scales[0], b.Data[31] = 127, 127
	checkNaNSearch(t, b, q[:])
	y[63] = 0x7c00
	q[63] = 1
	d, s := y.DotNorm32(q[:])
	assert.True(t, math.IsInf(float64(d), 1) && math.IsInf(float64(s), 1))
	assert.True(t, math.IsNaN(float64(y.Cosine32(q[:]))))
}

func checkQueries[V Vector](t *testing.T, x V) {
	q := make([]float32, x.Len())
	i := len(q) - 1
	q[i] = 1
	x.Encode(q)
	for _, v := range []float32{0, math.SmallestNonzeroFloat32, -math.MaxFloat32, 0x1p-60, 0x1p30, float32(math.Inf(1)), float32(math.NaN())} {
		q[i] = v
		d, s := x.DotNorm32(q)
		c := x.Cosine32(q)
		require.Equal(t, float32(1), s)
		if math.IsNaN(float64(v)) {
			require.True(t, math.IsNaN(float64(d)))
		} else {
			require.Equal(t, v, d)
		}
		if v == 0 || math.IsInf(float64(v), 0) || math.IsNaN(float64(v)) {
			require.True(t, math.IsNaN(float64(c)))
		} else {
			require.Equal(t, float32(math.Copysign(1, float64(v))), c)
		}
	}
}

func checkNaNSearch[V Vector](t *testing.T, x V, q []float32) {
	d, s := x.DotNorm32(q)
	assert.True(t, math.IsNaN(float64(d)))
	assert.True(t, math.IsNaN(float64(s)))
	assert.True(t, math.IsNaN(float64(x.Cosine32(q))))
}

func checkScaledSearch[V Vector](t *testing.T, x V, q []float32, v float64, e E8M0) {
	if e == 255 {
		checkNaNSearch(t, x, q)
		return
	}
	a := math.Ldexp(v, int(e)-127)
	d, s := x.DotNorm32(q)
	assert.Equal(t, float32(a), d)
	assert.Equal(t, float32(a*a), s)
	assert.Equal(t, float32(1), x.Cosine32(q))
}

func TestSearchUnaligned(t *testing.T) {
	checkSearch(t, WrapFP4(make([]byte, 34)[1:], 65))
	checkSearch(t, WrapFP8(make([]byte, 66)[1:]))
	if runtime.GOARCH == "amd64" || runtime.GOARCH == "arm64" {
		checkSearch(t, WrapFP16Bytes(make([]byte, 131)[1:]))
	}
	checkSearch(t, WrapMXFP4Bytes(make([]byte, 35)[1:]))
	checkSearch(t, WrapMXFP8Bytes(make([]byte, 67)[1:]))
}

func FuzzSearch(f *testing.F) {
	for _, n := range []int{1, 31, 32, 33, 64, 65, 384} {
		buf := make([]byte, n)
		for i := range buf {
			buf[i] = byte(31 * i)
		}
		f.Add(buf)
	}
	f.Fuzz(func(t *testing.T, buf []byte) {
		n := min(len(buf), 3072)
		src, q := make([]float32, n), make([]float32, n)
		for i := range src {
			src[i] = float32(int8(buf[i])) / 16
			q[i] = float32(int8(buf[n-i-1])) / 32
		}
		fuzzSearch(t, NewFP4(n), src, q)
		fuzzSearch(t, NewFP8(n), src, q)
		fuzzSearch(t, NewFP16(n), src, q)
		n -= n % MXBlockSize
		fuzzSearch(t, NewMXFP4(n), src[:n], q[:n])
		fuzzSearch(t, NewMXFP8(n), src[:n], q[:n])
	})
}

func fuzzSearch[V Vector](t *testing.T, x V, src, q []float32) {
	x.Encode(src)
	var xy, xx, yy float64
	for i, v := range q {
		a, b := float64(x.At(i)), float64(v)
		xy += a * b
		xx += a * a
		yy += b * b
	}
	d, s := x.DotNorm32(q)
	length := math.Sqrt(xx * yy)
	require.InDelta(t, xy, d, length*2e-6)
	require.InDelta(t, xx, s, xx*2e-6)
	c := float64(x.Cosine32(q))
	if length == 0 {
		require.True(t, math.IsNaN(c))
		return
	}
	require.InDelta(t, xy/length, c, 2e-6)
}

// Each pair cancels exactly in wide lanes. A rounded first product
// followed by a float32 FMA would leave a large residual after scaling.
func TestSearchCancellation(t *testing.T) {
	x := NewMXFP4(64)
	x.Scales[0], x.Scales[1] = 240, 127
	x.Data[0], x.Data[8], x.Data[16] = 7, 7, 2
	var q [64]float32
	q[0], q[16], q[32] = 1.1, -1.1, 1
	d, n := x.DotNorm32(q[:])
	require.Equal(t, float32(1), d)
	require.True(t, math.IsInf(float64(n), 1))
}

func TestSearchUnits(t *testing.T) {
	t.Run("FP4", func(t *testing.T) { checkUnits(t, NewFP4(65), 0.5, 1) })
	t.Run("FP8", func(t *testing.T) { checkUnits(t, NewFP8(65), 0x1p-9, 9) })
	t.Run("FP16", func(t *testing.T) { checkUnits(t, NewFP16(65), 0x1p-24, 24) })
}

func checkUnits[V Vector](t *testing.T, x V, smallest float32, shift int) {
	var src, q [65]float32
	src[0], src[63], src[64] = smallest, smallest, smallest
	x.Encode(src[:])
	q[0] = float32(math.Ldexp(math.SmallestNonzeroFloat32, shift))
	d, s := x.DotNorm32(q[:])
	require.Equal(t, float32(math.SmallestNonzeroFloat32), d)
	require.Equal(t, 3*smallest*smallest, s)
	for _, v := range []float32{math.Nextafter32(0x1p24, 0), 0x1p24, -0x1p24, math.MaxFloat32} {
		q[63], q[64] = v, -v/2
		d, s = x.DotNorm32(q[:])
		require.Equal(t, smallest*(v/2), d)
		require.Equal(t, 3*smallest*smallest, s)
	}
}
