// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

//go:build noasm || (!amd64 && !arm64)

package floats

import "github.com/kelindar/floats/internal/ggml"

func qEncodeVector(dst []byte, src []float32, w int) bool { return false }
func qDecodeVector(dst []float32, src []byte, w int) bool { return false }
func (x qBlocks) reduce(y []byte, query []float32, w, op int) (float64, float64, float64) {
	x.checkReduction(y, query, w, op)
	return ggml.Reduce(x.data, y, query, w, op)
}

func qBatchVector[V Q4 | Q8]([]float32, []V, []float32, int, float64) int { return 0 }

func pairVector[X, Y Vector](x X, y Y, n, op int) (int, float64, float64, float64) { return 0, 0, 0, 0 }

func distanceQueryVector[X Vector](x X, q []float32) (int, float64) { return 0, 0 }
