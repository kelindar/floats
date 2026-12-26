//go:build (!amd64 && !arm64) || noasm

package floats

func lmDecodeVector([]float32, []byte, []float32, float32, int) int                       { return 0 }
func lmSearchVector(*[3]float64, []byte, []byte, []float32, []float32, int, int, int) int { return 0 }
