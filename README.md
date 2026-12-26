# Compressed vectors for Go

<p align="center">
    <img src="https://img.shields.io/github/go-mod/go-version/kelindar/floats" alt="Go version">
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT license"></a>
    <a href="https://pkg.go.dev/github.com/kelindar/floats"><img src="https://pkg.go.dev/badge/github.com/kelindar/floats.svg" alt="Go reference"></a>
</p>

A million 1,536-dimensional embeddings take 6.14 GB as `[]float32`. With
`floats.Q8` the same rows take 1.63 GB, or 864 MB with `floats.Q4`.
You can keep your query in float32 and search the compressed rows directly.

- **Vector operations.** Compute dot products, cosine similarity and squared Euclidean distance (`Quadrance`) across formats.
- **Batch search.** Score a collection of rows without allocating a decompression buffer or storing a norm per row.
- **GGML compatibility.** Read Q4_0 and Q8_0 blocks directly from an existing byte slice.
- **SIMD.** The package selects kernels at runtime on amd64 and arm64 and falls back to portable Go. No cgo or external libraries required.

[Getting started](#getting-started) · [Choosing a format](#choosing-a-format) · [Batch search](#batch-search) · [GGML tensors](#ggml-tensors) · [Benchmarks](#benchmarks)

## Getting started

Install with Go 1.27 or later.

```sh
go get github.com/kelindar/floats
```

Pass a `[]float32` to any vector constructor to encode the values immediately.
Pass an `int` instead to allocate a zero vector or borrow existing bytes.

```go
package main

import (
    "fmt"

    "github.com/kelindar/floats"
)

func main() {
    v := floats.NewFP16([]float32{3, 4, 0})

    query := []float32{1, 0, 0}
    fmt.Println(len(v.Bytes()))  // 6 bytes
    fmt.Println(v.Dot(query))    // 3
    fmt.Println(v.Cosine(query)) // 0.6
}
```

With a supplied buffer, the first argument determines whether the constructor
writes to it. Use `Encode` to reuse the same vector for new values.

```go
buf := make([]byte, floats.SizeFP16(len(values)))
v := floats.NewFP16(values, buf)         // Encode into buf.
view := floats.NewFP16(len(values), buf) // Borrow buf without writing.
v.Encode(other)                          // Overwrite the same storage.
fmt.Println(view.At(0))                  // Reads the updated value.
```

Use `v.At(i)` to read one value or `v.Decode(dst)` to fill a `[]float32`.
If you need both the dot product and the squared length of the stored row,
`dot, norm2 := v.DotNorm(query)` computes them in one pass.

## Choosing a format

For embeddings, start with Q8. It stores a scale for every 32 values so
small values can survive quantization. Q4 uses the same block size and
roughly half the space. FP16 is useful when precision matters more than size.

| Type | Encoding | Length | Bytes per 1,536 values | Recall@10 |
| --- | --- | --- | ---: | ---: |
| `Q8` | GGML Q8_0 | Multiple of 32 | 1,632 | 98.9% |
| `Q4` | GGML Q4_0 | Multiple of 32 | 864 | 88.9% |
| `FP16` | IEEE 754 binary16 | Any | 3,072 | 99.8% |
| `FP8` | E4M3FN | Any | 1,536 | 96.3% |
| `FP4` | E2M1 | Any | 768 | 0.6% |

Recall@10 measures how many of the ten closest float32 results also appear
in the compressed top ten. These [measurements](bench/accuracy/results.csv)
use 1,024 normalized Gaussian rows and 64 queries. Check [recall on your own data](bench/accuracy/README.md)
before picking a format.

FP4 and FP8 store values without a scale. FP4 rounds magnitudes below 0.25
to zero. In this test every FP4 row became a zero vector, so the few matches
came from tie-breaking.

For Q4 and Q8, pad both the rows and the query with zeros to the next
multiple of 32 if needed. You can convert between formats or compare them
directly as long as their lengths match.

```go
// input is a []float32 with 1,536 elements.
row := floats.NewQ8(input)

compact := floats.NewQ4(row.Len())
floats.Convert(compact, row)
fmt.Println(row.Cosine(compact))
fmt.Println(row.Quadrance(compact)) // Compare the compressed versions.
fmt.Println(row.Quadrance(input))   // Measure reconstruction error.
```

`Dot`, `DotNorm`, `Cosine` and `Quadrance` accept any vector format or an
equal-length `[]float32` on the right. `Quadrance` sums the squared differences between
coordinates. Smaller values mean closer neighbors. The SIMD kernels read the stored values
directly without allocating a decoded vector.

For generic code, use the matching package functions and the `floats.Vector`
constraint. It also exposes iteration, `Norm`, `Sum`, `MinMax`, `Scale`,
`Normalize` and `Axpy` on all five formats.

```go
func squaredError[V floats.Vector](row V, original []float32) float32 {
    return floats.Quadrance(row, original)
}
```

## Batch search

Suppose you have a collection of document embeddings and want the closest
document for each query. Encode the documents once and allocate one score
per document.

```go
// documents is a [][]float32 with 768 values per document.
rows := make([]floats.Q8, len(documents))
for i, doc := range documents {
    rows[i] = floats.NewQ8(doc)
}
scores := make([]float32, len(rows))
```

Reuse both slices for each query. `CosineBatch` computes the query norm
once and writes the similarity of `rows[i]` to `scores[i]`. Cosine is NaN
when either vector has a zero norm. The comparison
below skips NaNs and leaves `best` at -1 if no score is valid.

```go
// query is a []float32 with 768 values.
floats.CosineBatch(scores, rows, query)

best, highest := -1, float32(-2) // Cosine ranges from -1 to 1.
for i, score := range scores {
    if score > highest {
        best, highest = i, score
    }
}
fmt.Println(best)
```

For inner product search, use `floats.DotBatch(scores, rows, query)`.
Even if you normalized the original documents, quantization can change
their norms and the two rankings can differ.

## GGML tensors

If you already have a Q8_0 tensor, pass its bytes to `NewQ8` to skip
encoding. For GGUF files, locate the tensor payload first. This example
expects complete, consecutive rows with no padding between them.

```go
func borrowRows(raw []byte, dims int) []floats.Q8 {
    stride := floats.SizeQ8(dims)
    if stride == 0 || len(raw)%stride != 0 {
        panic("invalid Q8 tensor size")
    }

    rows := make([]floats.Q8, len(raw)/stride)
    for i := range rows {
        rows[i] = floats.NewQ8(dims, raw[i*stride:])
    }
    return rows
}
```

The constructor borrows exactly one row from the start of each slice.
You can pass the returned rows straight to `CosineBatch`. Keep the backing
bytes valid and unchanged during search, especially with memory-mapped
files. Assignment, `Slice` and `Bytes` share storage. Use `Clone` before
editing a row independently.

## Benchmarks

[kelindar/bench](https://github.com/kelindar/bench) measured 768-dimensional
vectors on an Intel Core i7-13700K with AVX2, Windows amd64 and Go 1.27.0.
Both the benchmark and its reference ran with one Go worker and SIMD enabled.

- `DotNorm` scores one row against a float32 query. The reference calls
  `row.Dot(query)` and `row.Dot(row)` separately.
- `DotBatch` and `CosineBatch` score 64 rows per operation. The reference
  loops over the same rows and calls `Dot` or `Cosine` for each one.

```text
name                 time/op      ops/s        allocs/op    vs ref
-------------------- ------------ ------------ ------------ ------------------
DotNorm/FP4/768      142.7 ns     7.0M         0             ❌ -50%
DotNorm/FP8/768      156.7 ns     6.4M         0             ✅ +9%
DotNorm/FP16/768     113.6 ns     8.8M         0             ❌ -40%
DotNorm/Q4/768       148.4 ns     6.7M         0             ✅ +23%
DotNorm/Q8/768       136.8 ns     7.3M         0             ✅ +19%
DotBatch/FP4/768     3.4 µs       293.5K       0             ❔ uncertain
DotBatch/FP8/768     4.4 µs       226.2K       0             ❔ uncertain
DotBatch/FP16/768    1.6 µs       643.9K       0             ✅ +40%
DotBatch/Q4/768      6.8 µs       147.8K       0             ✅ +10%
DotBatch/Q8/768      6.6 µs       151.7K       0             ❔ uncertain
CosineBatch/FP4/768  9.4 µs       106.1K       0             ✅ +20%
CosineBatch/FP8/768  10.5 µs      95.5K        0             ✅ +15%
CosineBatch/FP16/768 7.9 µs       127.3K       0             ✅ +21%
CosineBatch/Q4/768   8.7 µs       114.7K       0             ✅ +34%
CosineBatch/Q8/768   8.4 µs       118.8K       0             ✅ +20%
```

Run the comparisons from the `bench` directory with `GOMAXPROCS=1`.
The `-n` flag leaves saved results unchanged.

```sh
go run . -size 768 -bench DotNorm -n
go run . -size 768 -bench DotBatch -n
go run . -size 768 -bench CosineBatch -n
```

See [search benchmarks](bench/search/README.md) for 64 MiB scans and
[the benchmark guide](bench/README.md) for other operations.

## Upgrading from v0.2.2

Scalar `Add`, `Sub`, `Mul`, `Div` and `Sqrt` methods have been removed.
Compute with `float32` and round when storing the result, for example
`floats.New16(x.Float32() + y.Float32())`. Replace `v.DistanceSquared(y)`
with `v.Quadrance(y)`. See the [migration guide](REFERENCE.md#migration)
for method values and interfaces.

## Reference

- [Go API](https://pkg.go.dev/github.com/kelindar/floats) and [vector operations](REFERENCE.md#vector-operations)
- [GGML block layout](REFERENCE.md#ggml-block-layout) and [saving and loading vectors](REFERENCE.md#save-and-load-vectors)
- [Scalar conversions for Float4, Float8 and Float16](REFERENCE.md#scalars)
- [Building and testing](REFERENCE.md#implementation-and-validation) and [migration](REFERENCE.md#migration)

## License

Floats is available under the [MIT license](LICENSE). Copyright © 2026 Roman Atachiants.
