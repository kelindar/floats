//go:build baseline

package main

import "math"

// The previous API needs two reductions for a dot and squared norm.
func dotNorm[V vector[V]](x V, q []float32) (float32, float32) {
	return x.Dot32(q), x.Dot(x)
}

func cosine[V vector[V]](x V, q []float32) float32 {
	d, n := dotNorm(x, q)
	var m float64
	for _, v := range q {
		m += float64(v) * float64(v)
	}
	return float32(float64(d) / math.Sqrt(float64(n)*m))
}
