//go:build noasm || (!amd64 && !arm64)

package floats

func qEncodeVector(dst []byte, src []float32, w int) bool { return false }
func qDecodeVector(dst []float32, src []byte, w int) bool { return false }
func (x qBlocks) reduce(y []byte, query []float32, w, op int) (float64, float64, float64) {
	x.checkReduction(y, query, w, op)
	return qReduce(x.data, y, query, w, op)
}

func qBatchVector[V Q4 | Q8]([]float32, []V, []float32, int, float64) int { return 0 }
