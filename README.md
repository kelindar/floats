# floats

Store and search compressed vectors in Go. Compare two compressed rows
or score raw GGML tensor blocks against a float32 query without allocating
a decompression buffer.

Requires Go 1.27 or later. Includes SIMD for amd64 and arm64 and a portable Go fallback.
No cgo, GGML installation or native runtime library is required.

```sh
go get github.com/kelindar/floats
```

## Score a vector

```go
// input and query are []float32 of equal length, here a multiple of 32.
v := floats.NewQ8(len(input))
v.Encode(input)
score := v.Cosine(query)

decoded := make([]float32, v.Len())
v.Decode(decoded)
```

`Cosine`, `Dot` and `DotNorm` also accept another compressed vector in any
format. Use `dot, norm2 := v.DotNorm(query)` to get the dot product and
the squared length of `v` in one pass. Cosine returns NaN for zero norms.

## Choose a format

Start with **Q8** for embeddings. Choose **Q4** to roughly halve storage
or **FP16** for higher precision. FP4 and FP8 store unscaled values.
In FP4, magnitudes below 0.25 round to zero.

| Type | Representation | Length | Storage in bytes | Bytes at 1,536 |
| --- | --- | --- | --- | ---: |
| `FP4` | E2M1 | Any | ⌈n / 2⌉ | 768 |
| `FP8` | E4M3FN | Any | n | 1,536 |
| `FP16` | IEEE 754 binary16 | Any | 2n | 3,072 |
| `Q4` | GGML Q4_0 | Multiple of 32 | (n / 32) × 18 | 864 |
| `Q8` | GGML Q8_0 | Multiple of 32 | (n / 32) × 34 | 1,632 |

Q4 and Q8 share one scale per 32 values. Pad both rows and queries
with zeros to a multiple of 32 when needed.

## Search borrowed rows

Pass raw tensor bytes to a constructor to borrow storage without copying.
For GGUF files, locate the tensor payload first.

```go
// raw holds count consecutive GGML Q8_0 rows. n is a multiple of 32.
stride := floats.SizeQ8(n)
rows := make([]floats.Q8, count)
for i := range rows {
    rows[i] = floats.NewQ8(n, raw[i*stride:])
}
scores := make([]float32, len(rows))
floats.CosineBatch(scores, rows, query)
```

Reuse `rows` and `scores` across queries. Rows can come from separate buffers.
Keep the bytes valid and unchanged during search. `Bytes()` shares storage
with the original buffer. Use `Clone()` for an independent copy.

`CosineBatch` computes the query norm once and needs no cached row norms.
Use `DotBatch` for inner products. Both work with all five formats and
allocate nothing with preallocated buffers.

## Learn more

- [API reference](https://pkg.go.dev/github.com/kelindar/floats) and [vector operations](REFERENCE.md#vector-operations)
- [GGML layout](REFERENCE.md#ggml-block-layout), [serialization](REFERENCE.md#save-and-load-vectors) and [scalars](REFERENCE.md#scalars)
- [Search benchmarks](bench/search/README.md) and [retrieval accuracy](bench/accuracy/README.md)
- [Build and test](REFERENCE.md#implementation-and-validation) and [migration](REFERENCE.md#migration)
