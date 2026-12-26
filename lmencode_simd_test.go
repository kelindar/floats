//go:build (amd64 || arm64) && !noasm

package floats

import (
	"math"
	"math/rand/v2"
	"sort"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestLMEncodeSIMD(t *testing.T) {
	previous := dotProd
	t.Cleanup(func() { dotProd = previous })
	for _, wide := range []bool{previous, false} {
		dotProd = wide
		for _, w := range []int{4, 8} {
			cuts := lmCuts4[:]
			if w == 8 {
				cuts = lmCuts8[:]
			}
			src := []float32{0, math.Float32frombits(1 << 31), math.MaxFloat32, -math.MaxFloat32}
			for _, cut := range cuts {
				src = append(src, math.Nextafter32(cut, -10), cut, math.Nextafter32(cut, 10))
			}
			bins, size := len(lmBins8), float32(64)
			if w == 4 {
				bins, size = len(lmBins4), 4
			}
			for k := range bins {
				a := float32(k) / size
				src = append(src, math.Nextafter32(a, -10), a, math.Nextafter32(a, 10), -a)
			}
			r := rand.New(rand.NewPCG(27, 63))
			// Sweep between cuts too, including both ends of the
			// AVX-512 candidate polynomials' clamped domains.
			for i := -5120; i <= 5120; i++ {
				src = append(src, float32(i)/1024)
			}
			for len(src) < 16384 {
				src = append(src, float32(r.NormFloat64()))
			}
			dst := make([]byte, len(src)*w/8+2)
			for _, s := range []float32{1, 0.39, math.MaxFloat32, math.SmallestNonzeroFloat32} {
				n := lmEncodeVector(dst[1:], src, s, w)
				if vector {
					require.Equal(t, len(src), n)
				}
				require.Zero(t, dst[0])
				require.Zero(t, dst[len(dst)-1])
				for i, v := range src[:n] {
					want := sort.Search(len(cuts), func(j int) bool { return v/s <= cuts[j] })
					got := dst[1+i*w/8] >> (i * w % 8) & byte(1<<w-1)
					if got != byte(want) {
						require.Equalf(t, byte(want), got, "w=%d i=%d x=%g scale=%g", w, i, v, s)
					}
				}
			}

			for _, size := range []int{7, 8, 4096} {
				var sums, want [8]float64
				n, peak := lmStatsVector(src[:size], &sums)
				m := lmEncodeVector(dst[1:], src[:size], 1, w)
				require.Equal(t, n, m)
				var maxAbs float32
				for i, v := range src[:n] {
					want[i%8] += float64(v) * float64(v)
					maxAbs = max(maxAbs, float32(math.Abs(float64(v))))
				}
				require.Equal(t, want, sums)
				require.Equal(t, maxAbs, peak)
			}
		}
	}
}
