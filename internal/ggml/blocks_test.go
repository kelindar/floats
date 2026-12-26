// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

package ggml

import "testing"

func TestSignedPeak(t *testing.T) {
	var x [BlockSize]float32
	x[0], x[16] = 8, -8
	var buf [18]byte
	Encode(buf[:], x[:], 4)
	if ReadScale(buf[:]) != -1 || buf[2] != 0xf0 {
		t.Fatalf("first extremum must select negative scale, got %x", buf)
	}
	Decode(x[:], buf[:], 4)
	if x[0] != 8 || x[16] != -7 {
		t.Fatalf("decoded %v", x)
	}
}
