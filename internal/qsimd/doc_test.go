// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

//go:build (amd64 || arm64) && !noasm

package qsimd

import (
	"runtime"
	"testing"
	"unsafe"

	"golang.org/x/sys/cpu"
)

func TestDecode(t *testing.T) {
	if runtime.GOARCH == "amd64" && !(cpu.X86.HasAVX2 && cpu.X86.HasF16C) {
		t.Skip("requires AVX2 and F16C")
	}
	// Negative half scale and split-half nibble order.
	src := [18]byte{0, 0xbc}
	for i := range 16 {
		src[2+i] = byte(i | (15-i)<<4)
	}
	var dst [32]float32
	Decode(unsafe.Pointer(&dst), unsafe.Pointer(&src), 1, 4)
	for i := range 16 {
		if dst[i] != float32(8-i) || dst[16+i] != float32(i-7) {
			t.Fatalf("pair %d decoded as %g, %g", i, dst[i], dst[16+i])
		}
	}
}
