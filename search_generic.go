//go:build (!amd64 && !arm64) || noasm

package floats

func searchVector([]byte, []float32, int, bool) (int, float64, float64, float64) {
	return 0, 0, 0, 0
}
