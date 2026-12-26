//go:build baseline || prelm

package main

import "github.com/kelindar/bench"

func lmCases(*bench.B, bool, int) []measurement    { panic("LM unavailable on baseline") }
func batch[V vector[V]]([]float32, []V, []float32) { panic("batch unavailable on baseline") }
