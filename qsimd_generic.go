//go:build noasm || (!amd64 && !arm64)

package floats

func qEncodeVector(dst []byte, src []float32, w int) bool { return false }
func qDecodeVector(dst []float32, src []byte, w int) bool { return false }
func qReduceVector(x, y []byte, query []float32, w, op int) (float64, float64, float64) {
	return qReduce(x, y, query, w, op)
}
