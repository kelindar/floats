package floats

type formats interface{ FP4 | FP8 | FP16 | Q4 | Q8 }
type operand interface{ formats | []float32 }

// Dot returns x·y. The right operand can be any vector or []float32.
// Unequal lengths panic. Neither input is retained or modified.
func Dot[X Vector, Y operand](x X, y Y) float32 {
	if q, ok := any(y).([]float32); ok {
		return x.dot32(q)
	}
	d, _ := compressed(x, y, qDot)
	return d
}

// Cosine returns the cosine similarity of x and y, or NaN for a zero norm.
// The right operand can be any vector or []float32. Unequal lengths panic.
func Cosine[X Vector, Y operand](x X, y Y) float32 {
	if q, ok := any(y).([]float32); ok {
		return x.cosine32(q)
	}
	c, _ := compressed(x, y, qCosine)
	return c
}

// DotNorm returns x·y and x·x in one pass. The right operand can be any
// vector or []float32. Unequal lengths panic.
func DotNorm[X Vector, Y operand](x X, y Y) (dot, norm2 float32) {
	if q, ok := any(y).([]float32); ok {
		return x.dotNorm32(q)
	}
	return compressed(x, y, qDotNorm32)
}

func compressed[X Vector, Y operand](x X, y Y, op int) (float32, float32) {
	switch v := any(y).(type) {
	case FP4:
		return scorePair(x, v, op)
	case FP8:
		return scorePair(x, v, op)
	case FP16:
		return scorePair(x, v, op)
	case Q4:
		return scorePair(x, v, op)
	default:
		return scorePair(x, any(y).(Q8), op)
	}
}

func scorePair[X Vector, Y interface {
	Vector
	dot(Y) float32
	cosine(Y) float32
}](x X, y Y, op int) (float32, float32) {
	if a, ok := any(x).(Y); ok {
		switch op {
		case qDot:
			return a.dot(y), 0
		case qCosine:
			return a.cosine(y), 0
		}
	}
	n := x.Len()
	if n != y.Len() {
		panic("floats: unequal lengths")
	}
	var xy, xx, yy float64
	for i := range n {
		a, b := float64(x.At(i)), float64(y.At(i))
		xy += a * b
		if op != qDot {
			xx += a * a
		}
		if op == qCosine {
			yy += b * b
		}
	}
	if op == qCosine {
		return similarity(xy, xx, yy), 0
	}
	return float32(xy), float32(xx)
}

// Dot returns the inner product. See [Dot].
func (x FP4) Dot[Y operand](y Y) float32 { return Dot(x, y) }

// Cosine returns cosine similarity, or NaN for a zero norm. See [Cosine].
func (x FP4) Cosine[Y operand](y Y) float32 { return Cosine(x, y) }

// DotNorm returns x·y and x·x in one pass. See [DotNorm].
func (x FP4) DotNorm[Y operand](y Y) (dot, norm2 float32) { return DotNorm(x, y) }

// Dot returns the inner product. See [Dot].
func (x FP8) Dot[Y operand](y Y) float32 { return Dot(x, y) }

// Cosine returns cosine similarity, or NaN for a zero norm. See [Cosine].
func (x FP8) Cosine[Y operand](y Y) float32 { return Cosine(x, y) }

// DotNorm returns x·y and x·x in one pass. See [DotNorm].
func (x FP8) DotNorm[Y operand](y Y) (dot, norm2 float32) { return DotNorm(x, y) }

// Dot returns the inner product. See [Dot].
func (x FP16) Dot[Y operand](y Y) float32 { return Dot(x, y) }

// Cosine returns cosine similarity, or NaN for a zero norm. See [Cosine].
func (x FP16) Cosine[Y operand](y Y) float32 { return Cosine(x, y) }

// DotNorm returns x·y and x·x in one pass. See [DotNorm].
func (x FP16) DotNorm[Y operand](y Y) (dot, norm2 float32) { return DotNorm(x, y) }

// Dot returns the inner product. See [Dot].
func (x Q4) Dot[Y operand](y Y) float32 {
	if q, ok := any(y).([]float32); ok {
		return x.dot32(q)
	}
	return Dot(x, y)
}

// Cosine returns cosine similarity, or NaN for a zero norm. See [Cosine].
func (x Q4) Cosine[Y operand](y Y) float32 {
	if q, ok := any(y).([]float32); ok {
		return x.cosine32(q)
	}
	return Cosine(x, y)
}

// DotNorm returns x·y and x·x in one pass. See [DotNorm].
func (x Q4) DotNorm[Y operand](y Y) (dot, norm2 float32) {
	if q, ok := any(y).([]float32); ok {
		return x.dotNorm32(q)
	}
	return DotNorm(x, y)
}

// Dot returns the inner product. See [Dot].
func (x Q8) Dot[Y operand](y Y) float32 {
	if q, ok := any(y).([]float32); ok {
		return x.dot32(q)
	}
	return Dot(x, y)
}

// Cosine returns cosine similarity, or NaN for a zero norm. See [Cosine].
func (x Q8) Cosine[Y operand](y Y) float32 {
	if q, ok := any(y).([]float32); ok {
		return x.cosine32(q)
	}
	return Cosine(x, y)
}

// DotNorm returns x·y and x·x in one pass. See [DotNorm].
func (x Q8) DotNorm[Y operand](y Y) (dot, norm2 float32) {
	if q, ok := any(y).([]float32); ok {
		return x.dotNorm32(q)
	}
	return DotNorm(x, y)
}
