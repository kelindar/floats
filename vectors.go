package floats

import (
	"iter"
	"math"
	"unsafe"
)

// FP4 is a borrowed view of two E2M1 elements per byte, low nibble first.
type FP4 struct {
	data []byte
	n    int
}

func nibble(data []byte, i int) float32 {
	return Float4(data[i/2] >> uint(i%2*4)).Float32()
}

// Dot returns the inner product of two packed vectors. Unequal lengths panic.
func (x FP4) Dot(y FP4) float32 {
	if x.n != y.n {
		panic("floats: unequal lengths")
	}
	n, sum := packedDotVector(x.data, y.data, x.n)
	for ; n+1 < x.n; n += 2 {
		a, b := x.data[n/2], y.data[n/2]
		sum += float64(table4[a&15]*table4[b&15] + table4[a>>4]*table4[b>>4])
	}
	if n < x.n {
		sum += float64(nibble(x.data, n) * nibble(y.data, n))
	}
	return float32(sum)
}

// Dot32 returns the inner product with a float32 query. Unequal lengths panic.
func (x FP4) Dot32(y []float32) float32 {
	if x.n != len(y) {
		panic("floats: unequal lengths")
	}
	n, sum := packedDot32Vector(x.data, y)
	for ; n+1 < x.n; n += 2 {
		v := x.data[n/2]
		sum += table4[v&15] * y[n]
		sum += table4[v>>4] * y[n+1]
	}
	if n < x.n {
		sum += nibble(x.data, n) * y[n]
	}
	// A product or lane sum may overflow before an opposite term cancels
	// it. Retry only nonfinite reductions, widening both operands first.
	if math.Float32bits(sum)&0x7fffffff >= 0x7f800000 {
		return x.dot32Retry(y)
	}
	return sum
}

// Neumaier summation retains small residuals even if they precede two
// canceling products larger than MaxFloat32. Every product fits exactly
// in float64 when the query is finite.
func (x FP4) dot32Retry(y []float32) float32 {
	var sum, correction float64
	for i, v := range y {
		p := float64(nibble(x.data, i)) * float64(v)
		next := sum + p
		if math.Abs(sum) >= math.Abs(p) {
			correction += (sum - next) + p
		} else {
			correction += (p - next) + sum
		}
		sum = next
	}
	// An infinite query can make the correction NaN through Inf - Inf.
	if math.IsInf(sum, 0) {
		return float32(sum)
	}
	return float32(sum + correction)
}

// SizeFP4 returns the bytes needed for n elements. Invalid lengths panic.
// The byte count excludes the serialized element count.
func SizeFP4(n int) int {
	if n < 0 {
		panic("floats: invalid FP4 length")
	}
	return n/2 + n%2
}

// NewFP4 allocates n zero elements or borrows the first SizeFP4(n)
// bytes of one buffer without clearing it. Invalid lengths, a short
// buffer or multiple buffers panic.
func NewFP4(n int, src ...[]byte) FP4 {
	return FP4{storage(SizeFP4(n), src), n}
}

// Len returns the number of elements, excluding any padding.
func (x FP4) Len() int { return x.n }

// Bytes returns the underlying storage. Changes are visible through x.
func (x FP4) Bytes() []byte { return x.data }

// At returns the value at i.
func (x FP4) At(i int) float32 {
	if uint(i) >= uint(x.n) {
		panic("floats: index out of range")
	}
	return nibble(x.data, i)
}

// Set replaces the value at i without changing the adjacent nibble.
func (x FP4) Set(i int, v float32) {
	if uint(i) >= uint(x.n) {
		panic("floats: index out of range")
	}
	shift := uint(i % 2 * 4)
	x.data[i/2] = x.data[i/2]&^(15<<shift) | New4(v).Bits()<<shift
}

// Encode rounds exactly Len values into x and clears the unused high nibble.
func (x FP4) Encode(src []float32) {
	if len(src) != x.n {
		panic("floats: unequal lengths")
	}
	n := packedEncodeVector(x.data, src)
	for i := n; i+1 < x.n; i += 2 {
		x.data[i/2] = New4(src[i]).Bits() | New4(src[i+1]).Bits()<<4
	}
	if x.n%2 != 0 {
		x.data[x.n/2] = New4(src[x.n-1]).Bits()
	}
}

// Decode writes Len values into dst. A short destination panics before writing.
func (x FP4) Decode(dst []float32) {
	if len(dst) < x.n {
		panic("floats: short destination")
	}
	n := packedDecodeVector(dst[:x.n], x.data)
	for i := n; i < x.n; i++ {
		dst[i] = nibble(x.data, i)
	}
}

// FP8 is a vector of E4M3FN bytes. Slicing shares the backing storage.
type FP8 []Float8

// SizeFP8 returns the bytes needed for n elements. Invalid lengths panic.
func SizeFP8(n int) int {
	if n < 0 {
		panic("floats: invalid FP8 length")
	}
	return n
}

// NewFP8 allocates n zero elements or borrows the first SizeFP8(n)
// bytes of one buffer without clearing it. Invalid lengths, a short
// buffer or multiple buffers panic.
func NewFP8(n int, src ...[]byte) FP8 {
	data := storage(SizeFP8(n), src)
	return unsafe.Slice((*Float8)(unsafe.Pointer(unsafe.SliceData(data))), n)
}

// Len returns the number of elements.
func (x FP8) Len() int { return len(x) }

// At returns the value at i.
func (x FP8) At(i int) float32 { return x[i].Float32() }

// Set rounds v and stores it at i.
func (x FP8) Set(i int, v float32) { x[i] = New8(v) }

// Encode rounds exactly Len values into x.
func (x FP8) Encode(src []float32) {
	if len(src) != len(x) {
		panic("floats: unequal lengths")
	}
	encode(x, src)
}

// Decode writes Len values into dst. A short destination panics before writing.
func (x FP8) Decode(dst []float32) { decode(dst, x) }

// Dot returns the inner product with an equal-length vector.
func (x FP8) Dot(y FP8) float32 { return dot(x, y) }

// Dot32 returns the inner product with an equal-length float32 query.
func (x FP8) Dot32(y []float32) float32 { return dot32(x, y) }

// Sum returns the sum of the elements.
func (x FP8) Sum() float32 { return sum(x) }

// Norm returns the Euclidean length.
func (x FP8) Norm() float32 { return norm(x) }

// Cosine returns cosine similarity, or NaN for a zero norm.
func (x FP8) Cosine(y FP8) float32 { return cosine(x, y) }

// DistanceSquared returns the squared Euclidean distance.
func (x FP8) DistanceSquared(y FP8) float32 { return distanceSquared(x, y) }

// MinMax returns both extrema. Empty input panics.
func (x FP8) MinMax() (float32, float32) { return minMax(x) }

// Scale multiplies all values by factor in place.
func (x FP8) Scale(factor float32) { scale(x, factor) }

// Normalize writes a unit vector into dst, or zeros for a zero vector.
func (x FP8) Normalize(dst []float32) { normalize(dst, x) }

// FP16 is a vector of native binary16 words. Slicing shares the backing storage.
type FP16 []Float16

// SizeFP16 returns the bytes needed for n elements. Invalid lengths panic.
// The size must fit in an int.
func SizeFP16(n int) int {
	if n < 0 || n > math.MaxInt/2 {
		panic("floats: invalid FP16 length")
	}
	return 2 * n
}

// NewFP16 allocates n zero elements or borrows the first SizeFP16(n)
// bytes of one buffer without clearing it. Invalid lengths, a short
// buffer or multiple buffers panic.
// Words use native byte order. Any byte offset works on amd64 and arm64.
// Elsewhere, supply two-byte aligned storage.
func NewFP16(n int, src ...[]byte) FP16 {
	data := storage(SizeFP16(n), src)
	return unsafe.Slice((*Float16)(unsafe.Pointer(unsafe.SliceData(data))), n)
}

// Len returns the number of elements.
func (x FP16) Len() int { return len(x) }

// At returns the value at i.
func (x FP16) At(i int) float32 { return x[i].Float32() }

// Set rounds v and stores it at i.
func (x FP16) Set(i int, v float32) { x[i] = New16(v) }

// Encode rounds exactly Len values into x.
func (x FP16) Encode(src []float32) {
	if len(src) != len(x) {
		panic("floats: unequal lengths")
	}
	encode(x, src)
}

// Decode writes Len values into dst. A short destination panics before writing.
func (x FP16) Decode(dst []float32) { decode(dst, x) }

// Dot returns the inner product with an equal-length vector.
func (x FP16) Dot(y FP16) float32 { return dot(x, y) }

// Dot32 returns the inner product with an equal-length float32 query.
func (x FP16) Dot32(y []float32) float32 { return dot32(x, y) }

// Sum returns the sum of the elements.
func (x FP16) Sum() float32 { return sum(x) }

// Norm returns the Euclidean length.
func (x FP16) Norm() float32 { return norm(x) }

// Cosine returns cosine similarity, or NaN for a zero norm.
func (x FP16) Cosine(y FP16) float32 { return cosine(x, y) }

// DistanceSquared returns the squared Euclidean distance.
func (x FP16) DistanceSquared(y FP16) float32 { return distanceSquared(x, y) }

// MinMax returns both extrema. Empty input panics.
func (x FP16) MinMax() (float32, float32) { return minMax(x) }

// Scale multiplies all values by factor in place.
func (x FP16) Scale(factor float32) { scale(x, factor) }

// Normalize writes a unit vector into dst, or zeros for a zero vector.
func (x FP16) Normalize(dst []float32) { normalize(dst, x) }

// The packed and scaled formats share bounded scratch space for transforms.
// Each chunk uses the SIMD decoders and never retains an expanded vector.
type compact struct {
	data     []byte
	scales   []E8M0
	n, width int
}

func (x FP4) compact() compact   { return compact{x.data, nil, x.n, 4} }
func (x MXFP4) compact() compact { return compact{x.Data, x.Scales, x.Len(), 4} }
func (x MXFP8) compact() compact { return compact{x.Data, x.Scales, x.Len(), 8} }

func (x compact) block(i int) mxBlocks {
	start := i / MXBlockSize
	stride := 4 * x.width
	return mxBlocks{x.data[start*stride:][:stride], x.scales[start : start+1]}
}

func (x compact) read(i int, dst []float32) int {
	n := min(MXBlockSize, x.n-i)
	if x.scales == nil {
		NewFP4(n, x.data[i/2:]).Decode(dst)
	} else {
		x.block(i).dequantize(dst, x.width)
	}
	return n
}

func (x compact) scale(factor float32) {
	var buf [MXBlockSize]float32
	for i := x.scaleVector(factor); i < x.n; i += MXBlockSize {
		n := x.read(i, buf[:])
		for j := range buf[:n] {
			buf[j] *= factor
		}
		if x.scales == nil {
			NewFP4(n, x.data[i/2:]).Encode(buf[:n])
		} else {
			x.block(i).quantize(buf[:], x.width)
		}
	}
}

func (x compact) at(i int) float32 {
	if x.scales == nil {
		return nibble(x.data, i)
	}
	return mxBlocks{x.data, x.scales}.element(i, x.width) * x.scales[i/MXBlockSize].Float32()
}

func (x compact) sum() float32 {
	n, s := x.sumVector()
	for i := n; i < x.n; i++ {
		s += float64(x.at(i))
	}
	return float32(s)
}

func (x compact) minMax() (float32, float32) {
	if x.n == 0 {
		panic("floats: empty input")
	}
	n, lo, hi := x.minMaxVector()
	for i := n; i < x.n; i++ {
		v := x.at(i)
		lo = min(lo, v)
		hi = max(hi, v)
	}
	if lo != lo || hi != hi {
		nan := float32(math.NaN())
		return nan, nan
	}
	return lo, hi
}

func (x compact) distanceSquared(y compact) float32 {
	if x.n != y.n {
		panic("floats: unequal lengths")
	}
	n, s := x.distanceVector(y)
	if x.scales != nil {
		for b := n / MXBlockSize; b < len(x.scales); b++ {
			sx, sy := x.scales[b].Float32(), y.scales[b].Float32()
			if x.width == 4 {
				a, c := x.data[b*16:][:16], y.data[b*16:][:16]
				for i, v := range a {
					lo := float64(table4[v&15]*sx) - float64(table4[c[i]&15]*sy)
					hi := float64(table4[v>>4]*sx) - float64(table4[c[i]>>4]*sy)
					s += lo * lo
					s += hi * hi
				}
			} else {
				a, c := x.data[b*32:][:32], y.data[b*32:][:32]
				for i, v := range a {
					d := float64(table8[v]*sx) - float64(table8[c[i]]*sy)
					s += d * d
				}
			}
		}
		return float32(s)
	}
	for i := n; i < x.n; i++ {
		d := float64(x.at(i)) - float64(y.at(i))
		s += d * d
	}
	return float32(s)
}

func similarity(xy, xx, yy float64) float32 {
	return float32(min(1.0, max(-1.0, xy/math.Sqrt(xx*yy))))
}

// Keep the length in float64 until after normalization. MX blocks can
// represent finite values outside the float32 range.
func (x compact) norm() float64 {
	if x.n == 0 {
		return 0
	}
	if x.scales == nil {
		v := FP4{x.data, x.n}
		return math.Sqrt(float64(v.Dot(v)))
	}
	v := mxBlocks{x.data, x.scales}
	return math.Sqrt(mxDotDispatch(v, v, x.width))
}

// Apply MX scales in float64 before narrowing the normalized result.
// A finite MX component can exceed the range of a float32.
func (x compact) normalize(dst []float32) {
	if len(dst) < x.n {
		panic("floats: short destination")
	}
	length := x.norm()
	if length == 0 {
		clear(dst[:x.n])
		return
	}
	inv := 1 / length
	values := mxBlocks{x.data, x.scales}
	for i := x.normalizeVector(dst, inv); i < x.n; i++ {
		factor := inv
		if x.scales != nil {
			factor *= float64(x.scales[i/MXBlockSize].Float32())
		}
		dst[i] = float32(float64(values.element(i, x.width)) * factor)
	}
}

// Sum returns the sum of the elements.
func (x FP4) Sum() float32 { return x.compact().sum() }

// Norm returns the Euclidean length.
func (x FP4) Norm() float32 { return float32(x.compact().norm()) }

// Cosine returns cosine similarity, or NaN for a zero norm.
func (x FP4) Cosine(y FP4) float32 {
	if x.n != y.n {
		panic("floats: unequal lengths")
	}
	n, sums := packedCosineVector(x, y)
	for i := n; i < x.n; i++ {
		a, b := float64(nibble(x.data, i)), float64(nibble(y.data, i))
		sums[0] += a * b
		sums[1] += a * a
		sums[2] += b * b
	}
	return similarity(sums[0], sums[1], sums[2])
}

// DistanceSquared returns the squared Euclidean distance.
func (x FP4) DistanceSquared(y FP4) float32 { return x.compact().distanceSquared(y.compact()) }

// MinMax returns both extrema. Empty input panics.
func (x FP4) MinMax() (float32, float32) { return x.compact().minMax() }

// Scale multiplies all values in place and rounds to E2M1.
func (x FP4) Scale(factor float32) { x.compact().scale(factor) }

// Normalize writes a unit vector into dst, or zeros for a zero vector.
func (x FP4) Normalize(dst []float32) {
	x.compact().normalize(dst)
}

// Sum returns the sum of the elements.
func (x MXFP4) Sum() float32 { return x.compact().sum() }

// Norm returns the Euclidean length.
func (x MXFP4) Norm() float32 { return float32(x.compact().norm()) }

// Cosine returns cosine similarity, or NaN for a zero norm.
func (x MXFP4) Cosine(y MXFP4) float32 {
	return mxBlocks(x).cosine(mxBlocks(y), 4)
}

// DistanceSquared returns the squared Euclidean distance.
func (x MXFP4) DistanceSquared(y MXFP4) float32 { return x.compact().distanceSquared(y.compact()) }

// MinMax returns both extrema. Empty input panics.
func (x MXFP4) MinMax() (float32, float32) { return x.compact().minMax() }

// Scale multiplies all values in place and recomputes block scales.
func (x MXFP4) Scale(factor float32) { x.compact().scale(factor) }

// Normalize writes a unit vector into dst, or zeros for a zero vector.
func (x MXFP4) Normalize(dst []float32) {
	x.compact().normalize(dst)
}

// Sum returns the sum of the elements.
func (x MXFP8) Sum() float32 { return x.compact().sum() }

// Norm returns the Euclidean length.
func (x MXFP8) Norm() float32 { return float32(x.compact().norm()) }

// Cosine returns cosine similarity, or NaN for a zero norm.
func (x MXFP8) Cosine(y MXFP8) float32 {
	return mxBlocks(x).cosine(mxBlocks(y), 8)
}

// DistanceSquared returns the squared Euclidean distance.
func (x MXFP8) DistanceSquared(y MXFP8) float32 { return x.compact().distanceSquared(y.compact()) }

// MinMax returns both extrema. Empty input panics.
func (x MXFP8) MinMax() (float32, float32) { return x.compact().minMax() }

// Scale multiplies all values in place and recomputes block scales.
func (x MXFP8) Scale(factor float32) { x.compact().scale(factor) }

// Normalize writes a unit vector into dst, or zeros for a zero vector.
func (x MXFP8) Normalize(dst []float32) {
	x.compact().normalize(dst)
}

// All returns an iterator over indexes and decoded values in order.
func (x FP4) All() iter.Seq2[int, float32] {
	return func(yield func(int, float32) bool) {
		for i := range x.Len() {
			if !yield(i, x.At(i)) {
				return
			}
		}
	}
}

// All returns an iterator over indexes and decoded values in order.
func (x FP8) All() iter.Seq2[int, float32] {
	return func(yield func(int, float32) bool) {
		for i := range x.Len() {
			if !yield(i, x.At(i)) {
				return
			}
		}
	}
}

// All returns an iterator over indexes and decoded values in order.
func (x FP16) All() iter.Seq2[int, float32] {
	return func(yield func(int, float32) bool) {
		for i := range x.Len() {
			if !yield(i, x.At(i)) {
				return
			}
		}
	}
}

// All returns an iterator over indexes and decoded values in order.
func (x MXFP4) All() iter.Seq2[int, float32] {
	x.Len() // Validate the borrowed storage before yielding.
	return func(yield func(int, float32) bool) {
		for b, e := range x.Scales {
			scale := e.Float32()
			for j := range MXBlockSize {
				i := b*MXBlockSize + j
				if !yield(i, nibble(x.Data, i)*scale) {
					return
				}
			}
		}
	}
}

// All returns an iterator over indexes and decoded values in order.
func (x MXFP8) All() iter.Seq2[int, float32] {
	x.Len() // Validate the borrowed storage before yielding.
	return func(yield func(int, float32) bool) {
		for b, e := range x.Scales {
			scale := e.Float32()
			for j := range MXBlockSize {
				i := b*MXBlockSize + j
				if !yield(i, Float8(x.Data[i]).Float32()*scale) {
					return
				}
			}
		}
	}
}
