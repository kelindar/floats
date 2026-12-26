//go:build (amd64 || arm64) && !noasm

package floats

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/stretchr/testify/require"
)

// Check every index with unaligned buffers, then repeat without wide
// instructions to exercise the AVX2 path on AVX-512 machines.
func TestLMSearchSIMD(t *testing.T) {
	previous := dotProd
	t.Cleanup(func() { dotProd = previous })
	r := rand.New(rand.NewPCG(26, 68))
	for _, wide := range []bool{previous, false} {
		dotProd = wide
		for _, w := range []int{4, 8} {
			book := lmBook4[:]
			if w == 8 {
				book = lmBook8[:]
			}
			for _, n := range []int{7, 8, 16, 31, 32, 63, 128, 256, 1537} {
				x := make([]byte, n+1)[1:]
				y := make([]byte, n+1)[1:]
				q := make([]float32, n+1)[1:]
				dst := make([]float32, n+2)[1:]
				for i := range x {
					x[i], y[i] = byte(i), byte(r.Uint32())
					q[i] = float32(r.NormFloat64())
				}
				at := func(z []byte, i int) float64 { return float64(book[z[i*w/8]>>(i*w%8)&byte(1<<w-1)]) }
				for _, scale := range []float32{1, -2.3, math.SmallestNonzeroFloat32, math.MaxFloat32} {
					m := lmDecodeVector(dst[:n], x, book, scale, w)
					for i := range m {
						want := float32(at(x, i)) * scale
						if math.Float32bits(dst[i]) != math.Float32bits(want) {
							require.Equalf(t, want, dst[i], "w=%d lane=%d wide=%v", w, i, wide)
						}
					}
					require.Zero(t, dst[m])
				}
				for op := range 7 {
					var got, want [3]float64
					const sx, sy = float32(.3), float32(-1.8)
					if op == 6 {
						got[1], got[2] = float64(sx), float64(sy)
					}
					m := lmSearchVector(&got, x, y, q, book, n, w, op)
					if m == 0 {
						continue
					}
					if vector {
						require.GreaterOrEqual(t, m, n-15)
					}
					for i := range m {
						a, b := at(x, i), at(y, i)
						if op < 3 {
							b = float64(q[i])
						}
						switch op {
						case 6:
							d := float64(float32(a)*sx) - float64(float32(b)*sy)
							want[0] += d * d
						case 5:
							want[1] += a * a
						default:
							want[0] += a * b
							if op == 1 || op == 2 || op == 4 {
								want[1] += a * a
							}
							if op == 2 || op == 4 {
								want[2] += b * b
							}
						}
					}
					eps := 1e-12
					if op == 0 || op == 3 {
						eps = 2e-6
					}
					for k, v := range got {
						require.InDeltaf(t, want[k], v, eps*float64(m), "w=%d op=%d n=%d k=%d wide=%v", w, op, n, k, wide)
					}
				}
			}
		}
	}
}
