//go:build !baseline

package main

func dotNorm[V vector[V]](x V, q []float32) (float32, float32) { return x.DotNorm32(q) }
func cosine[V vector[V]](x V, q []float32) float32             { return x.Cosine32(q) }
