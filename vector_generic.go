// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

//go:build (!amd64 && !arm64) || noasm

package floats

func encodeVector[T scalar]([]T, []float32) int             { return 0 }
func decodeVector[T scalar]([]float32, []T) int             { return 0 }
func dotVector[T scalar]([]T, []T) (int, float32)           { return 0, 0 }
func sumVector[T scalar]([]T) (int, float32)                { return 0, 0 }
func dot32Vector[T scalar]([]T, []float32) (int, float32)   { return 0, 0 }
func distanceVector[T scalar]([]T, []T) (int, float32)      { return 0, 0 }
func cosineVector[T scalar]([]T, []T) (int, [3]float32)     { return 0, [3]float32{} }
func minmaxVector[T scalar](x []T) (int, float32, float32)  { v := widen(x[0]); return 1, v, v }
func scaleVector[T scalar]([]T, float32) int                { return 0 }
func normalizeVector[T scalar]([]float32, []T, float32) int { return 0 }
func squaresVector[T scalar]([]T) (int, float32)            { return 0, 0 }

func cosineHalf(dst []float32, rows []FP16, q []float32, inv float64) { cosineFlat(dst, rows, q, inv) }

func singleVector([]float32, []float32, int) (int, [3]float64) { return 0, [3]float64{} }
func singleExtrema(x []float32) (int, float32, float32)        { return 1, x[0], x[0] }
func singleScale([]float32, []float32, float64) int            { return 0 }
func singleAxpy([]float32, []float32, float32) int             { return 0 }
