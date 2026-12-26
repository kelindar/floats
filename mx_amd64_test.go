//go:build !noasm

package floats

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestOperationFallbacks(t *testing.T) {
	old, prod := vector, dotProd
	t.Cleanup(func() { vector, dotProd = old, prod })
	dotProd = false
	checkRows(t, NewFP4, 128)
	checkRows(t, NewFP16, 128)
	checkRows(t, NewMXFP4, 128)
	x := NewFP4(128)
	x.Set(0, 1)
	assert.Equal(t, float32(1), x.Cosine(x))
	vector = false
	checkSource(t, NewMXFP4(64))
	checkSource(t, NewMXFP8(64))
	checkRows(t, NewFP4, 32)
	checkRows(t, NewMXFP8, 32)
	assert.Equal(t, float32(1), x.Cosine(x))
}

func TestMixedParity(t *testing.T) {
	old := vector
	t.Cleanup(func() { vector = old })
	q := make([]float32, 768)
	for i := range q {
		q[i] = float32(i%31-15) / 8
	}
	x := NewMXFP8(len(q))
	x.Encode(q)
	want := x.Dot(x)
	d, n := x.DotNorm32(q)
	c := x.Cosine32(q)
	vector = false
	assert.Equal(t, want, x.Dot(x))
	dot, norm := x.DotNorm32(q)
	assert.Equal(t, d, dot)
	assert.Equal(t, n, norm)
	assert.Equal(t, c, x.Cosine32(q))
}

func TestSearchFallbacks(t *testing.T) {
	old, prod := vector, dotProd
	t.Cleanup(func() { vector, dotProd = old, prod })
	dotProd = false
	t.Run("baseline", TestSearch)
	t.Run("baseline-special", TestSearchExtremes)
	t.Run("baseline-units", TestSearchUnits)
	t.Run("baseline-cancellation", TestSearchCancellation)
	vector = false
	t.Run("portable", TestSearch)
	t.Run("portable-special", TestSearchExtremes)
}
