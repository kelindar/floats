//go:build !noasm

package floats

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

// This test must stay serial. Only disable hardware support, never force it on.
func TestPortableDispatch(t *testing.T) {
	previous := vector
	vector = false
	t.Cleanup(func() { vector = previous })
	checkMetrics[Float16](t)
	checkMX(t, 4, 2)
	checkMX(t, 8, 8)
	var src, dst [32]float32
	src[0], src[31] = 1, 2
	x := NewMXFP4(32)
	x.Encode(src[:])
	x.Decode(dst[:])
	assert.Equal(t, src, dst)
	assert.Equal(t, float32(5), x.Dot(x))
	assert.Equal(t, float32(1), x.Cosine(x))
	assert.Equal(t, float32(5), x.Dot32(src[:]))
	x.Normalize(dst[:])
	x.Decode(dst[:])
	x.Scale(2)
	assert.Equal(t, float32(6), x.Sum())
	assert.Equal(t, float32(0), x.DistanceSquared(x))
	lo, hi := x.MinMax()
	assert.Zero(t, lo)
	assert.Equal(t, float32(4), hi)
	src[0] = FromBits16(0x7c00).Float32()
	x.Encode(src[:])
	assert.Equal(t, E8M0(255), x.Scales[0])
	p := NewFP4(32)
	p.Encode(dst[:])
	p.Decode(src[:])
	assert.Equal(t, dst, src)
	assert.Equal(t, float32(5), p.Dot(p))
	assert.Equal(t, float32(5), p.Dot32(src[:]))
}
