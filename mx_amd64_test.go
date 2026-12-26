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
