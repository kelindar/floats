// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

package floats

import (
	"bytes"
	"encoding/binary"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/kelindar/floats/internal/ggml"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestQTransforms(t *testing.T) {
	r := rand.New(rand.NewPCG(251, 398))
	for _, w := range []int{4, 8} {
		stride := 2 + 4*w
		for n := 1; n <= 48; n++ {
			x := qBlocks{make([]byte, n*stride+1)[1:]}
			for i := range x.data {
				x.data[i] = byte(r.Uint32())
			}
			for i := 0; i < len(x.data); i += stride {
				binary.LittleEndian.PutUint16(x.data[i:], uint16(r.Uint32())&0xfbff)
			}
			if n == 1 {
				x.data[0], x.data[1] = 0, 128
			}
			if n == 2 {
				x.data[0], x.data[1] = 0, 124
			}
			a, b := x.minMax(w)
			c, d := ggml.Extrema(x.data, w)
			equal := func(a, b float32) bool {
				return math.Float32bits(a) == math.Float32bits(b) || math.IsNaN(float64(a)) && math.IsNaN(float64(b))
			}
			require.True(t, equal(a, c) && equal(b, d))
			require.True(t, equal(x.sum(w), ggml.Sum(x.data, w)))
			assert.Equal(t, ggml.Equal(x.data, x.data, w), x.equal(x.data, w))

			got := make([]float32, n*32+1)[1:]
			want := make([]float32, n*32)
			alpha := r.Float32()
			for i := range got {
				got[i] = float32(r.NormFloat64())
				want[i] = got[i]
			}
			x.axpy(got, alpha, w)
			ggml.Axpy(x.data, want, alpha, w)
			for i := range got {
				if !equal(got[i], want[i]) {
					t.Fatal("axpy", w, i, got[i], want[i])
				}
			}
			x.normalize(got, w)
			if length := x.norm(w); length != 0 {
				x.normalizeGo(want, 1/length, w)
				for i := range got {
					if !equal(got[i], want[i]) {
						t.Fatal("normalize", w, i, got[i], want[i])
					}
				}
			}
		}
	}
}

// A large running sum followed by a half subnormal and cancellation
// must use the original elementwise summation order.
func TestQSumOrder(t *testing.T) {
	x := NewQ8(32 * 7)
	for b := range 7 {
		data := x.data[34*b:][:34]
		d := float32(65504)
		if b == 3 {
			d = 0x1p-24
			data[2] = 1
			data[3] = 1
		} else {
			if b > 3 {
				d = -d
			}
			for j := range 32 {
				data[j+2] = 127
			}
		}
		binary.LittleEndian.PutUint16(data, New16(d).Bits())
	}
	assert.Equal(t, ggml.Sum(x.data, 8), x.Sum())
}

func TestQScaleBits(t *testing.T) {
	x := NewQ4(65536 * 32)
	for i := range 65536 {
		binary.LittleEndian.PutUint16(x.data[i*18:], uint16(i))
	}
	for _, factor := range []float32{1.5, 0, -1, 0x1p-26, math.MaxFloat32, float32(math.Inf(-1)), float32(math.NaN())} {
		a, b := x.Clone(), x.Clone()
		a.Scale(factor)
		ggml.Scale(b.data, factor, 4)
		if !bytes.Equal(a.Bytes(), b.Bytes()) {
			for i, z := range a.data {
				if z != b.data[i] {
					t.Fatalf("%x x %v: got %x want %x", i/18, factor, z, b.data[i])
				}
			}
		}
	}
}
