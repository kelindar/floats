package floats

// encode writes one rounded value per source element into caller-owned dst.
// It panics before writing if dst is short. No slices are retained.
func encode[T scalar](dst []T, src []float32) {
	if len(dst) < len(src) {
		panic("floats: short destination")
	}
	n := encodeVector(dst, src)
	if n == len(src) {
		return
	}
	switch out := any(dst).(type) {
	case []Float4:
		for i := n; i < len(src); i++ {
			out[i] = New4(src[i])
		}
	case []Float8:
		for i := n; i < len(src); i++ {
			out[i] = New8(src[i])
		}
	case []Float16:
		for i := n; i < len(src); i++ {
			out[i] = New16(src[i])
		}
	}
}

// decode widens src into caller-owned dst. It panics before writing if dst
// is short. No slices are retained.
func decode[T scalar](dst []float32, src []T) {
	if len(dst) < len(src) {
		panic("floats: short destination")
	}
	n := decodeVector(dst, src)
	if n == len(src) {
		return
	}
	switch in := any(src).(type) {
	case []Float4:
		for i := n; i < len(src); i++ {
			dst[i] = in[i].Float32()
		}
	case []Float8:
		for i := n; i < len(src); i++ {
			dst[i] = in[i].Float32()
		}
	case []Float16:
		for i := n; i < len(src); i++ {
			dst[i] = in[i].Float32()
		}
	}
}

// dot returns the inner product of equal-length slices, accumulating in
// float32. Summation order may vary by CPU. Unequal lengths panic.
func dot[T scalar](a, b []T) float32 {
	if len(a) != len(b) {
		panic("floats: unequal lengths")
	}
	n, sum := dotVector(a, b)
	if n == len(a) {
		return sum
	}
	a, b = a[n:], b[n:]
	switch x := any(a).(type) {
	case []Float4:
		y := any(b).([]Float4)
		for i, v := range x {
			sum += v.Float32() * y[i].Float32()
		}
	case []Float8:
		y := any(b).([]Float8)
		for i, v := range x {
			sum += v.Float32() * y[i].Float32()
		}
	case []Float16:
		y := any(b).([]Float16)
		for i := range x {
			sum += x[i].Float32() * y[i].Float32()
		}
	}
	return sum
}
