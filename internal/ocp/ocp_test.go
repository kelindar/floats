// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

package ocp

import (
	"math"
	"testing"
)

func TestRoundTrip(t *testing.T) {
	for i := range 256 {
		b := byte(i)
		if Encode4(math.Float32bits(Decode4(b))) != b&15 {
			t.Fatalf("E2M1 low nibble of %02x", b)
		}
		if Encode8(math.Float32bits(Decode8(b))) != b {
			t.Fatalf("E4M3FN %02x", b)
		}
	}
}
