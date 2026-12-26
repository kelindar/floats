// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

package ggml

import "testing"

func TestCross(t *testing.T) {
	var a [18]byte
	var b [34]byte
	a[1], b[1] = 0xbc, 0x3c // -1 and +1
	for i := range 16 {
		a[2+i] = 0x88
	}
	a[2], b[18] = 0x78, 0x80 // +1 and -128 at position 16
	dot, xx, yy := Reduce(a[:], b[:], nil, 4, Cross)
	if dot != -128 || xx != 1 || yy != 16384 {
		t.Fatalf("got %g, %g, %g", dot, xx, yy)
	}
}
