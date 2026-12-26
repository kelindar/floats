// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

//go:build noasm || (!amd64 && !arm64)

package floats

import "github.com/kelindar/floats/internal/ggml"

func (x qBlocks) scale(factor float32, w int)                     { ggml.Scale(x.data, factor, w) }
func (x qBlocks) axpyInto(dst []float32, alpha float32, w int)    { ggml.Axpy(x.data, dst, alpha, w) }
func (x qBlocks) normalizeInto(dst []float32, inv float64, w int) { x.normalizeGo(dst, inv, w) }
func (x qBlocks) sum(w int) float32                               { return ggml.Sum(x.data, w) }
func (x qBlocks) extrema(w int) (float32, float32)                { return ggml.Extrema(x.data, w) }
