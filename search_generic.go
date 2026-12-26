//go:build (!amd64 && !arm64) || noasm

package floats

func searchVector([]byte, []E8M0, []float32, int, bool) (int, float64, float64, float64) {
	return 0, 0, 0, 0
}
