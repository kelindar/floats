//go:build !noasm

package floats

// Go's arm64 baseline includes Advanced SIMD and half-precision conversion.
const vector = true
