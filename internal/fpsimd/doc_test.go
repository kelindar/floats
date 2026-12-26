// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

//go:build (amd64 || arm64) && !noasm

package fpsimd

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
	src := [8]uint16{0, 0x8000, 0x3c00, 0xc000, 1, 0x400, 0x7bff, 0xfbff}
	want := [8]float32{0, 0, 1, -2, 0x1p-24, 0x1p-14, 65504, -65504}
	var dst [8]float32
	Decode16(unsafe.Pointer(&dst), unsafe.Pointer(&src), len(src))
	if dst != want {
		t.Fatalf("decoded %v, want %v", dst, want)
	}
}
