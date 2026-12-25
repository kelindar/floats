//go:build (!amd64 && !arm64) || noasm

package floats

func encodeVector[T scalar]([]T, []float32) int             { return 0 }
func decodeVector[T scalar]([]float32, []T) int             { return 0 }
func dotVector[T scalar]([]T, []T) (int, float32)           { return 0, 0 }
func sumVector[T scalar]([]T) (int, float32)                { return 0, 0 }
func dot32Vector[T scalar]([]T, []float32) (int, float32)   { return 0, 0 }
func distanceVector[T scalar]([]T, []T) (int, float32)      { return 0, 0 }
func cosineVector[T scalar]([]T, []T) (int, [3]float32)     { return 0, [3]float32{} }
func minmaxVector[T scalar](x []T) (int, float32, float32)  { v := x[0].Float32(); return 1, v, v }
func scaleVector[T scalar]([]T, []T, float32) int           { return 0 }
func normalizeVector[T scalar]([]float32, []T, float32) int { return 0 }
func squaresVector[T scalar]([]T) (int, float32)            { return 0, 0 }
