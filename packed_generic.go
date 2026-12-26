// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

//go:build (!amd64 && !arm64) || noasm

package floats

func packedDotVector([]byte, []byte, int) (int, float64) { return 0, 0 }

func packedDot32Vector([]byte, []float32) (int, float32) { return 0, 0 }

func packedEncodeVector([]byte, []float32) int { return 0 }
func packedDecodeVector([]float32, []byte) int { return 0 }

func (x FP4) sumVector() (int, float64)             { return 0, 0 }
func (x FP4) distanceVector(y FP4) (int, float64)   { return 0, 0 }
func (x FP4) minMaxVector() (int, float32, float32) { v := x.at(0); return 1, v, v }

func (x FP4) scaleVector(float32) int                { return 0 }
func (x FP4) normalizeVector([]float32, float64) int { return 0 }

func axpyVector([]float32, []byte, int, float32) int { return 0 }

func batchVector[V Vector]([]float32, []V, []float32) int { return 0 }
func packedCosineVector(FP4, FP4) (int, [3]float64)       { return 0, [3]float64{} }
func convertVector[D, S Vector](dst D, src S, n int) int  { return 0 }
