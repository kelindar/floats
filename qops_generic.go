// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

//go:build noasm || (!amd64 && !arm64)

package floats

func (x qBlocks) scale(factor float32, w int)                     { x.scaleGo(factor, w) }
func (x qBlocks) axpyInto(dst []float32, alpha float32, w int)    { x.axpyGo(dst, alpha, w) }
func (x qBlocks) normalizeInto(dst []float32, inv float64, w int) { x.normalizeGo(dst, inv, w) }
func (x qBlocks) sum(w int) float32                               { return x.sumGo(w) }
func (x qBlocks) extrema(w int) (float32, float32)                { return x.extremaGo(w) }
