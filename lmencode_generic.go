//go:build (!amd64 && !arm64) || noasm

package floats

func lmStatsVector([]float32, *[8]float64) (int, float32) { return 0, 0 }
func lmEncodeVector([]byte, []float32, float32, int) int  { return 0 }
