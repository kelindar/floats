//go:build (!amd64 && !arm64) || noasm

package floats

func equalVector([]byte, []byte, int, int) (int, bool) { return 0, true }
