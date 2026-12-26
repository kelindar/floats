package floats

import "math"

// MXBlockSize is the number of elements sharing an OCP MX scale.
const MXBlockSize = 32

// E8M0 encodes 2^(e-127) for e in [0,254]. Code 255 represents NaN.
type E8M0 byte

// Float32 returns the scale factor, including the subnormal scale 2^-127.
func (e E8M0) Float32() float32 {
	switch e {
	case 0:
		return 0x1p-127
	case 255:
		return float32(math.NaN())
	default:
		return math.Float32frombits(uint32(e) << 23)
	}
}

// MXFP4 borrows caller-owned E2M1 data and E8M0 scales. Each scale
// corresponds to 16 bytes in low-nibble-first order. Slices must not overlap.
type MXFP4 struct {
	Data   []byte
	Scales []E8M0
}

// MXFP8 borrows caller-owned E4M3FN data and E8M0 scales. Each scale
// corresponds to 32 bytes. Slices must not overlap.
type MXFP8 struct {
	Data   []byte
	Scales []E8M0
}

type mxBlocks MXFP4

func (x mxBlocks) validate(width int) int {
	stride := width * 4
	if len(x.Data)%stride != 0 || len(x.Data)/stride != len(x.Scales) {
		panic("floats: invalid MX block storage")
	}
	return len(x.Scales) * MXBlockSize
}

// Encode writes complete 32-element blocks to x. Storage must match src
// exactly or it panics before writing. A nonfinite input marks its block NaN.
func (x MXFP4) Encode(src []float32) { mxBlocks(x).quantize(src, 4) }

// Encode writes complete 32-element blocks to x using the MXFP4 length
// and nonfinite-input rules.
func (x MXFP8) Encode(src []float32) { mxBlocks(x).quantize(src, 8) }

func (x mxBlocks) quantize(src []float32, w int) {
	if x.validate(w) != len(src) {
		panic("floats: unequal lengths")
	}
	if len(src) == 0 || quantizeVector(x, src, w) {
		return
	}
	for block := range x.Scales {
		v := src[block*MXBlockSize:][:MXBlockSize]
		var peak uint32
		for _, f := range v {
			peak = max(peak, math.Float32bits(f)&0x7fffffff)
		}
		// Align the largest normal exponent with E2M1's 2 or E4M3's 8.
		emax := 2
		if w == 8 {
			emax = 8
		}
		e := max(int(peak>>23)-emax, 0)
		dst := x.Data[block*w*4:][:w*4]
		if peak >= 0x7f800000 {
			x.Scales[block] = 255
			clear(dst)
			continue
		}
		x.Scales[block] = E8M0(e)
		inv := E8M0(254 - e).Float32()
		if w == 4 {
			for i := range dst {
				dst[i] = New4(v[2*i]*inv).Bits() | New4(v[2*i+1]*inv).Bits()<<4
			}
		} else {
			for i := range dst {
				dst[i] = New8(v[i] * inv).Bits()
			}
		}
	}
}

func (x mxBlocks) element(i, w int) float32 {
	if w == 4 {
		return nibble(x.Data, i)
	}
	return Float8(x.Data[i]).Float32()
}

// Decode expands x into dst. Invalid storage or a short destination panics before writing.
func (x MXFP4) Decode(dst []float32) { mxBlocks(x).dequantize(dst, 4) }

// Decode expands x into dst. Invalid storage or a short destination panics before writing.
func (x MXFP8) Decode(dst []float32) { mxBlocks(x).dequantize(dst, 8) }

func (x mxBlocks) dequantize(dst []float32, w int) {
	n := x.validate(w)
	if len(dst) < n {
		panic("floats: short destination")
	}
	if n == 0 || dequantizeVector(dst, x, w) {
		return
	}
	for b, e := range x.Scales {
		s := e.Float32()
		for i := b * MXBlockSize; i < (b+1)*MXBlockSize; i++ {
			dst[i] = x.element(i, w) * s
		}
	}
}

// Dot computes a scaled inner product. Invalid or unequal block counts panic.
func (x MXFP4) Dot(y MXFP4) float32 { return float32(mxBlocks(x).dot(mxBlocks(y), 4)) }

// Dot computes a scaled inner product. Invalid or unequal block counts panic.
func (x MXFP8) Dot(y MXFP8) float32 { return float32(mxBlocks(x).dot(mxBlocks(y), 8)) }

func (x mxBlocks) dot(y mxBlocks, w int) float64 {
	if x.validate(w) != y.validate(w) {
		panic("floats: unequal lengths")
	}
	if len(x.Scales) == 0 {
		return 0
	}
	return mxDotDispatch(x, y, w)
}

func (x mxBlocks) dotPortable(y mxBlocks, w int) float64 {
	var sum float64
	for b, e := range x.Scales {
		var partial float32
		if w == 4 {
			a, c := x.Data[b*16:][:16], y.Data[b*16:][:16]
			for i, v := range a {
				partial += table4[v&15]*table4[c[i]&15] + table4[v>>4]*table4[c[i]>>4]
			}
		} else {
			a, c := x.Data[b*32:][:32], y.Data[b*32:][:32]
			for i, v := range a {
				partial += table8[v] * table8[c[i]]
			}
		}
		sum += float64(partial) * float64(e.Float32()) * float64(y.Scales[b].Float32())
	}
	return sum
}

// Dot32 computes a scaled inner product with a float32 query. Invalid storage or unequal lengths panic.
func (x MXFP4) Dot32(y []float32) float32 { return mxBlocks(x).dot32(y, 4) }

// Dot32 computes a scaled inner product with a float32 query. Invalid storage or unequal lengths panic.
func (x MXFP8) Dot32(y []float32) float32 { return mxBlocks(x).dot32(y, 8) }

func (x mxBlocks) dot32(y []float32, w int) float32 {
	if x.validate(w) != len(y) {
		panic("floats: unequal lengths")
	}
	if len(y) == 0 {
		return 0
	}
	return mxDot32Dispatch(x, y, w)
}

func (x mxBlocks) dot32Portable(y []float32, w int) float32 {
	var sum float64
	for b, e := range x.Scales {
		var partial float64
		q := y[b*MXBlockSize:][:MXBlockSize]
		if w == 4 {
			for i, v := range x.Data[b*16:][:16] {
				partial += float64(table4[v&15]) * float64(q[2*i])
				partial += float64(table4[v>>4]) * float64(q[2*i+1])
			}
		} else {
			for i, v := range x.Data[b*32:][:32] {
				partial += float64(table8[v]) * float64(q[i])
			}
		}
		sum += partial * float64(e.Float32())
	}
	return float32(sum)
}

func newMX(n, width int) mxBlocks {
	if n < 0 || n%MXBlockSize != 0 {
		panic("floats: MX length must be a nonnegative multiple of 32")
	}
	blocks := n / MXBlockSize
	return mxBlocks{make([]byte, blocks*width*4), make([]E8M0, blocks)}
}

// NewMXFP4 allocates n zero elements. The length must be a multiple of MXBlockSize.
func NewMXFP4(n int) MXFP4 { return MXFP4(newMX(n, 4)) }

// WrapMXFP4 borrows data and scales without copying. Invalid block sizes panic.
func WrapMXFP4(data []byte, scales []E8M0) MXFP4 {
	x := MXFP4{data, scales}
	mxBlocks(x).validate(4)
	return x
}

// Len returns the number of elements.
func (x MXFP4) Len() int { return mxBlocks(x).validate(4) }

// At returns the value at i including its block scale.
func (x MXFP4) At(i int) float32 {
	if uint(i) >= uint(x.Len()) {
		panic("floats: index out of range")
	}
	return nibble(x.Data, i) * x.Scales[i/MXBlockSize].Float32()
}

// NewMXFP8 allocates n zero elements. The length must be a multiple of MXBlockSize.
func NewMXFP8(n int) MXFP8 { return MXFP8(newMX(n, 8)) }

// WrapMXFP8 borrows data and scales without copying. Invalid block sizes panic.
func WrapMXFP8(data []byte, scales []E8M0) MXFP8 {
	x := MXFP8{data, scales}
	mxBlocks(x).validate(8)
	return x
}

// Len returns the number of elements.
func (x MXFP8) Len() int { return mxBlocks(x).validate(8) }

// At returns the value at i including its block scale.
func (x MXFP8) At(i int) float32 {
	if uint(i) >= uint(x.Len()) {
		panic("floats: index out of range")
	}
	return Float8(x.Data[i]).Float32() * x.Scales[i/MXBlockSize].Float32()
}

func (x mxBlocks) cosine(y mxBlocks, w int) float32 {
	if x.validate(w) != y.validate(w) {
		panic("floats: unequal lengths")
	}
	return mxCosineDispatch(x, y, w)
}

func mxCosinePortable(x, y mxBlocks, w int) float32 {
	return similarity(x.dotPortable(y, w), x.dotPortable(x, w), y.dotPortable(y, w))
}
