// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

package half

import (
	"math"
	"testing"
)

func TestRoundTrip(t *testing.T) {
	for i := range 1 << 16 {
		bits := uint16(i)
		want := bits
		if bits&0x7fff > 0x7c00 {
			want |= 0x0200
		}
		if got := EncodeBits(math.Float32bits(Decode(bits))); got != want {
			t.Fatalf("%04x round trip got %04x, want %04x", bits, got, want)
		}
	}
}
