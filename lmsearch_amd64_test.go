//go:build !noasm

package floats

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/stretchr/testify/require"
)

// Compare both dispatch paths, including every lane, before and after
// a full group and with unaligned query and payload addresses.
func TestLMByteLookup(t *testing.T) {
	if !dotProd || !lmVBMI {
		t.Skip("requires AVX-512 VBMI")
	}
	t.Cleanup(func() { lmVBMI = true })
	r := rand.New(rand.NewPCG(31, 51))
	for _, n := range []int{16, 63, 64, 65, 79, 80, 127, 128, 192, 256, 384, 768, 1536, 3072, 3079} {
		x := NewLMFP8(n, make([]byte, SizeLMFP8(n)+1)[1:])
		q := make([]float32, n+1)[1:]
		for i := range q {
			q[i] = float32(r.NormFloat64())
		}
		x.Encode(q)
		x.Scale(-1.25)
		y := x.Clone()
		scores := func(enabled bool) [8]uint32 {
			lmVBMI = enabled
			d, s := x.DotNorm32(q)
			return [8]uint32{
				math.Float32bits(x.Dot32(q)), math.Float32bits(d), math.Float32bits(s), math.Float32bits(x.Cosine32(q)),
				math.Float32bits(x.Dot(y)), math.Float32bits(x.Cosine(y)), math.Float32bits(x.Norm()), math.Float32bits(x.DistanceSquared(y)),
			}
		}
		for k := range 12 {
			for i := range q {
				x.Bytes()[i] = byte(r.Uint32())
				q[i] = float32(r.NormFloat64())
				if k == 0 {
					x.Bytes()[i] = byte(i)
				}
			}
			if k == 1 {
				q[n-1] = math.MaxFloat32
			}
			require.Equalf(t, scores(false), scores(true), "n=%d trial=%d", n, k)
		}
	}
}
