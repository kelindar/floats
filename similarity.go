// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

package floats

import "github.com/kelindar/floats/internal/ggml"

type formats interface {
	FP4 | FP8 | FP16 | FP32 | Q4 | Q8
}
type operand interface{ formats | []float32 }

// Dot returns x·y. The right operand can be any vector or []float32.
// Unequal lengths panic. Neither input is retained or modified.
func Dot[X Vector, Y operand](x X, y Y) float32 {
	if q, ok := any(y).([]float32); ok {
		return x.dot32(q)
	}
	d, _ := compressed(x, y, ggml.Dot)
	return d
}

// Cosine returns the cosine similarity of x and y, or NaN for a zero norm.
// The right operand can be any vector or []float32. Unequal lengths panic.
func Cosine[X Vector, Y operand](x X, y Y) float32 {
	if q, ok := any(y).([]float32); ok {
		return x.cosine32(q)
	}
	c, _ := compressed(x, y, ggml.Cosine)
	return c
}

// DotNorm returns x·y and x·x in one pass. The right operand can be any
// vector or []float32. Unequal lengths panic.
func DotNorm[X Vector, Y operand](x X, y Y) (dot, norm2 float32) {
	if q, ok := any(y).([]float32); ok {
		return x.dotNorm32(q)
	}
	return compressed(x, y, ggml.DotNorm)
}

// Quadrance returns the squared Euclidean (L2) distance between x and y.
// It sums the squared coordinate differences without taking a square root.
// The right operand may be any vector or []float32. Unequal lengths panic.
// Neither input is retained or modified.
func Quadrance[X Vector, Y operand](x X, y Y) float32 {
	if q, ok := any(y).([]float32); ok {
		if v, ok := any(x).(FP32); ok {
			d, _, _ := v.reduce(q, singleDistance)
			return float32(d)
		}
		if x.Len() != len(q) {
			panic("floats: unequal lengths")
		}
		i, sum := distanceQueryVector(x, q)
		if i < len(q) {
			sum = quadranceTail(x, q[i:], i, sum)
		}
		return float32(sum)
	}
	d, _ := compressed(x, y, ggml.Distance)
	return d
}

// Dispatch once for the portable loop and any partial SIMD block.
// Q vectors always end on a block boundary, so read each scale once.
func quadranceTail[X Vector](x X, q []float32, start int, sum float64) float64 {
	add := func(a, b float32) {
		d := float64(a) - float64(b)
		sum += d * d
	}
	switch v := any(x).(type) {
	case FP4:
		data := v.data[start/2:]
		for i, c := range data[:len(q)/2] {
			add(Float4(c).Float32(), q[2*i])
			add(Float4(c>>4).Float32(), q[2*i+1])
		}
		if len(q)%2 != 0 {
			add(Float4(data[len(q)/2]).Float32(), q[len(q)-1])
		}
	case FP8:
		for i, c := range v[start:] {
			add(c.Float32(), q[i])
		}
	case FP16:
		for i, c := range v[start:] {
			add(c.Float32(), q[i])
		}
	case Q4:
		for b := v.data; len(b) > 0; b = b[18:] {
			scale := ggml.ReadScale(b)
			block := q[:QBlockSize]
			for j, c := range b[2:18] {
				add(scale*float32(int(c&15)-8), block[j])
			}
			for j, c := range b[2:18] {
				add(scale*float32(int(c>>4)-8), block[j+16])
			}
			q = q[QBlockSize:]
		}
	case Q8:
		for b := v.data; len(b) > 0; b = b[34:] {
			scale := ggml.ReadScale(b)
			block := q[:QBlockSize]
			for j, c := range b[2:34] {
				add(scale*float32(int8(c)), block[j])
			}
			q = q[QBlockSize:]
		}
	}
	return sum
}

func compressed[X Vector, Y operand](x X, y Y, op int) (float32, float32) {
	switch v := any(y).(type) {
	case FP4:
		return scoreFP(x, v, op)
	case FP8:
		return scoreFP(x, v, op)
	case FP16:
		return scoreFP(x, v, op)
	case FP32:
		if a, ok := any(x).(FP32); ok {
			switch op {
			case ggml.Dot:
				return a.dot32(v), 0
			case ggml.Cosine:
				return a.cosine32(v), 0
			case ggml.DotNorm:
				return a.dotNorm32(v)
			default:
				d, _, _ := a.reduce(v, singleDistance)
				return float32(d), 0
			}
		}
		return scoreValues(x, v, op)
	case Q4:
		return scoreQ(x, v, 4, op)
	default:
		return scoreQ(x, any(y).(Q8), 8, op)
	}
}

func scoreFP[X Vector, Y interface {
	Vector
	dot(Y) float32
	cosine(Y) float32
	distance(Y) float32
}](x X, y Y, op int) (float32, float32) {
	if a, ok := any(x).(Y); ok {
		switch op {
		case ggml.Distance:
			return a.distance(y), 0
		case ggml.Dot:
			return a.dot(y), 0
		case ggml.Cosine:
			return a.cosine(y), 0
		}
	}
	return scoreValues(x, y, op)
}

func scoreQ[X, Y Vector](x X, y Y, w, op int) (float32, float32) {
	var a qBlocks
	var width int
	switch v := any(x).(type) {
	case Q4:
		a, width = qBlocks(v), 4
	case Q8:
		a, width = qBlocks(v), 8
	default:
		return scoreValues(x, y, op)
	}
	if op == ggml.Distance {
		if width != w {
			return scoreValues(x, y, op)
		}
		d, _, _ := a.reduce(y.Bytes(), nil, w, ggml.Distance)
		return float32(d), 0
	}
	b := qBlocks{y.Bytes()}
	// The mixed kernel takes Q4 first. DotNorm needs the caller's norm.
	reduction := ggml.Cosine
	if op == ggml.Dot {
		reduction = ggml.Dot
	}
	if width != w {
		reduction = ggml.Cross
		if op == ggml.Dot {
			reduction = ggml.CrossDot
		}
	}
	reverse := width > w
	if reverse {
		a, b, width = b, a, w
	}
	xy, xx, yy := a.reduce(b.data, nil, width, reduction)
	if reverse {
		xx, yy = yy, xx
	}
	return scoreResult(op, xy, xx, yy)
}

func scoreValues[X, Y Vector](x X, y Y, op int) (float32, float32) {
	n := x.Len()
	if n != y.Len() {
		panic("floats: unequal lengths")
	}
	i, xy, xx, yy := pairVector(x, y, n, op)
	for ; i < n; i++ {
		a, b := float64(x.At(i)), float64(y.At(i))
		if op == ggml.Distance {
			d := a - b
			xy += d * d
			continue
		}
		xy += a * b
		if op != ggml.Dot {
			xx += a * a
		}
		if op == ggml.Cosine {
			yy += b * b
		}
	}
	return scoreResult(op, xy, xx, yy)
}

func scoreResult(op int, xy, xx, yy float64) (float32, float32) {
	if op == ggml.Cosine {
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
