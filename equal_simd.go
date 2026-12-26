// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

//go:build (amd64 || arm64) && !noasm

package floats

import (
	"unsafe"

	"github.com/kelindar/floats/internal/fpsimd"
)

// n is rounded down to a whole number of 16-byte groups by each caller.
func equalVector(x, y []byte, n, w int) (int, bool) {
	if !vector || n == 0 {
		return 0, true
	}
	return n, fpsimd.Equal(unsafe.Pointer(&x[0]), unsafe.Pointer(&y[0]), n/8*w, w) != 0
}
