//go:build (!amd64 && !arm64) || noasm

package floats

func packedDotVector([]byte, []byte, int) (int, float64) { return 0, 0 }

func packedDot32Vector([]byte, []float32) (int, float32) { return 0, 0 }

func quantizeVector(mxBlocks, []float32, int) bool { return false }

func dequantizeVector([]float32, mxBlocks, int) bool { return false }

func mxDotDispatch(x mxBlocks, y mxBlocks, w int) float64 { return x.dotPortable(y, w) }

func mxDot32Dispatch(x mxBlocks, y []float32, w int) float32 { return x.dot32Portable(y, w) }
func packedEncodeVector([]byte, []float32) int               { return 0 }
func packedDecodeVector([]float32, []byte) int               { return 0 }

func (x compact) sumVector() (int, float64)               { return 0, 0 }
func (x compact) distanceVector(y compact) (int, float64) { return 0, 0 }
func (x compact) minMaxVector() (int, float32, float32)   { v := x.at(0); return 1, v, v }

func (x compact) scaleVector(float32) int                { return 0 }
func (x compact) normalizeVector([]float32, float64) int { return 0 }

func mxCosineDispatch(x, y mxBlocks, w int) float32 { return mxCosinePortable(x, y, w) }

func axpyVector([]float32, []byte, []E8M0, int, float32) int { return 0 }

func batchVector[V Vector]([]float32, []V, []float32) int { return 0 }
func packedCosineVector(FP4, FP4) (int, [3]float64)       { return 0, [3]float64{} }
func convertVector[D, S Vector](dst D, src S, n int) int  { return 0 }
