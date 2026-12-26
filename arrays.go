// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

package floats

// encode writes one rounded value per source element into caller-owned dst.
// It panics before writing if dst is short. No slices are retained.
func encode[T scalar](dst []T, src []float32) {
	if len(dst) < len(src) {
		panic("floats: short destination")
	}
	for i := encodeVector(dst, src); i < len(src); i++ {
		// Keep the constructors directly visible to the compiler. A
		// generic rounding helper introduces a call per element.
		if width[T]() == 8 {
			dst[i] = T(New8(src[i]))
		} else {
			dst[i] = T(New16(src[i]))
		}
	}
}

// decode widens src into caller-owned dst. It panics before writing if dst
// is short. No slices are retained.
func decode[T scalar](dst []float32, src []T) {
	if len(dst) < len(src) {
		panic("floats: short destination")
	}
	for i := decodeVector(dst, src); i < len(src); i++ {
		dst[i] = widen(src[i])
	}
}

// dot returns the inner product of equal-length slices, accumulating in
// float32. Summation order may vary by CPU. Unequal lengths panic.
func dot[T scalar](a, b []T) float32 {
	if len(a) != len(b) {
		panic("floats: unequal lengths")
	}
	n, sum := dotVector(a, b)
	for i := n; i < len(a); i++ {
		sum += widen(a[i]) * widen(b[i])
	}
	return sum
}
