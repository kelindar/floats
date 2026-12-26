// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

//go:build !noasm

package floats

import (
	"unsafe"

	"github.com/kelindar/floats/internal/fpsimd"
	"golang.org/x/sys/cpu"
)

var vector = cpu.X86.HasAVX2 && cpu.X86.HasF16C

var dotProd = cpu.X86.HasAVX512F && cpu.X86.HasAVX512BW && cpu.X86.HasAVX512VNNI && cpu.X86.HasFMA

func packedDot32Native(x, y unsafe.Pointer, n int) float32 {
	if dotProd {
		return fpsimd.PackedDot32Wide(x, y, n)
	}
	return fpsimd.PackedDot32(x, y, n)
}

func packedBatchNative(out, rows, query unsafe.Pointer, n int) {
	if dotProd {
		fpsimd.PackedBatchWide(out, rows, query, n)
		return
	}
	fpsimd.PackedBatch(out, rows, query, n)
}

func packedCosineNative(out, x, y unsafe.Pointer, n int) {
	if dotProd && n%128 == 0 {
		fpsimd.PackedCosineWide(out, x, y, n)
		return
	}
	fpsimd.PackedCosine(out, x, y, n)
}

func flatWide(x, y unsafe.Pointer, n, w, query int) (float32, bool) {
	if dotProd {
		return fpsimd.FlatDotWide(x, y, n, w, query), true
	}
	return 0, false
}

func flatBatchNative(out, rows, query unsafe.Pointer, n, w int) {
	if dotProd {
		fpsimd.FlatBatchWide(out, rows, query, n, w)
		return
	}
	fpsimd.FlatBatch(out, rows, query, n, w)
}

func searchWide(out, x, y unsafe.Pointer, blocks, w int, cosine bool) bool {
	if !dotProd {
		return false
	}
	if cosine {
		fpsimd.Cosine32Wide(out, x, y, blocks, w)
	} else {
		fpsimd.DotNormWide(out, x, y, blocks, w)
	}
	return true
}

// The caller supplies a multiple of eight. Keep the wide prefix even
// when the last group needs AVX2. Source offsets count float32 bytes,
// destination offsets depend on the stored element width.
func encodeHalf(d, s unsafe.Pointer, n int) {
	if dotProd && n >= 16 {
		m := n &^ 15
		fpsimd.Encode16Wide(d, s, m)
		if m < n {
			fpsimd.Encode16(unsafe.Add(d, 2*m), unsafe.Add(s, 4*m), n-m)
		}
		return
	}
	fpsimd.Encode16(d, s, n)
}

func cosineHalf(dst []float32, rows []FP16, q []float32, inv float64) {
	if vector && dotProd && len(q)%32 == 0 {
		if fpsimd.CosineBatch16(unsafe.Pointer(&dst[0]), unsafe.Pointer(&rows[0]), unsafe.Pointer(&q[0]), len(rows), inv) != 0 {
			return
		}
	}
	cosineFlat(dst, rows, q, inv)
}

func encodeByte(d, s unsafe.Pointer, n int) {
	if dotProd && n >= 16 {
		m := n &^ 15
		fpsimd.Encode8Wide(d, s, m)
		if m < n {
			fpsimd.Encode8(unsafe.Add(d, m), unsafe.Add(s, 4*m), n-m)
		}
		return
	}
	fpsimd.Encode8(d, s, n)
}

func encodePacked(d, s unsafe.Pointer, n int) {
	if dotProd && n >= 32 {
		m := n &^ 31
		fpsimd.Encode4Wide(d, s, m)
		if m < n {
			fpsimd.PackedEncode(unsafe.Add(d, m/2), unsafe.Add(s, 4*m), n-m)
		}
		return
	}
	fpsimd.PackedEncode(d, s, n)
}
