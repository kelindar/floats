<p align="center">
<img width="300" height="100" src=".github/logo.png" alt="kelindar/floats">
<br>
<img src="https://img.shields.io/github/go-mod/go-version/kelindar/floats" alt="Go Version">
<a href="https://pkg.go.dev/github.com/kelindar/floats"><img src="https://pkg.go.dev/badge/github.com/kelindar/floats.svg" alt="Go Reference"></a>
<a href="https://goreportcard.com/report/github.com/kelindar/floats"><img src="https://goreportcard.com/badge/github.com/kelindar/floats" alt="Go Report Card"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT License"></a>
</p>

## Compressed Vectors for Go

This package provides **SIMD-accelerated operations on compressed vectors** for Go. You can search embeddings or multiply a matrix of quantized weights by a `[]float32` input directly, without unpacking the vectors into a temporary buffer.

A million 1,536-dimensional embeddings take **6.14 GB** as `float32`, **1.63 GB** as Q8, or **864 MB** as Q4. Your query stays in float32 in all three cases.

## Features

- **Six formats** covering FP4, FP8, FP16, FP32 and GGML-compatible Q4 and Q8.
- **Mixed precision** for dot products, cosine similarity and squared Euclidean distance across formats.
- **Zero-copy storage** for vectors backed by byte slices or memory-mapped tensors.
- **Allocation-free batch scoring** with reusable output buffers and no cached row norms.
- **SIMD kernels** generated with [gocc](https://github.com/kelindar/gocc) for amd64 and arm64, with runtime CPU detection and a portable Go fallback. No cgo required.

[Quick Start](#quick-start) · [Formats](#choosing-a-format) · [Batch Search](#batch-search) · [Linear Layers](#quantized-linear-layers) · [GGML](#ggml-tensors) · [Benchmarks](#benchmarks)

## Quick Start

Install with Go 1.27 or later.

```sh
go get github.com/kelindar/floats
```

```go
package main

import (
    "fmt"

    "github.com/kelindar/floats"
)

func main() {
    row := floats.NewFP16([]float32{3, 4, 0})
    query := []float32{1, 0, 0}

    fmt.Println(len(row.Bytes()))      // 6
    fmt.Println(row.Dot(query))        // 3
    fmt.Println(row.Cosine(query))     // 0.6
    fmt.Println(row.Quadrance(query))  // 20
}
```

Every constructor accepts either values to encode or a length. Pass a byte slice as the second argument to reuse storage.

```go
values := []float32{3, 4, 0}
buf := make([]byte, floats.SizeFP16(len(values)))

row := floats.NewFP16(values, buf)       // Encode into buf.
view := floats.NewFP16(len(values), buf) // Read existing bytes without writing.

row.Encode([]float32{5, 6, 7})
fmt.Println(view.At(0)) // 5
```

Use `row.Decode(dst)` to fill a float32 slice. Assignment, `Slice` and `Bytes` share storage. Use `Clone` for an independent copy.

### Working with float32 slices

Convert a slice to `FP32` to use the same vector operations without copying. For example, you can pool embeddings and normalize the result in place.

```go
pooled := make(floats.FP32, 3)
for _, embedding := range [][]float32{{1, 2, 0}, {2, 2, 0}} {
    floats.FP32(embedding).Axpy(pooled, 1)
}
pooled.Normalize(pooled) // [0.6 0.8 0]
```

`floats.FP32(values)` shares the slice. Use `floats.NewFP32(values)` for an independent copy. Normalizing a zero vector writes zeros. Cosine similarity with a zero vector returns NaN.

## Choosing a Format

For embeddings, start with **Q8**. It stores one scale per 32 values. **Q4** uses roughly half the space, while **FP16** preserves more precision and accepts any length.

| Type | Encoding | Bytes per 1,536 values | GloVe recall@10 | Food reviews recall@10 |
| --- | --- | ---: | ---: | ---: |
| `FP32` | IEEE 754 binary32 | 6,144 | Reference | Reference |
| `FP16` | IEEE 754 binary16 | 3,072 | 100.0% | 100.0% |
| `Q8` | GGML Q8_0 | 1,632 | 99.4% | 99.8% |
| `Q4` | GGML Q4_0 | 864 | 91.2% | 97.0% |
| `FP8` | E4M3FN | 1,536 | 96.6% | 99.3% |
| `FP4` | E2M1 | 768 | 74.9% | 0.9% |

Recall@10 measures how many of the ten closest float32 results also appear in the compressed top ten. The [GloVe](bench/accuracy/glove.csv) test pads 100 dimensions to 128. The [food reviews](bench/accuracy/food.csv) use 1,536 dimensions.

- **Q4 and Q8** require a multiple of 32 elements. If needed, pad both rows and queries with zeros.
- **FP4, FP8, FP16 and FP32** accept any length and store values without a scale. FP4 rounds magnitudes below 0.25 to zero. Every food review became a zero vector in FP4, so the few matches came from tie-breaking.

You can compare formats directly or use `Convert` to change the representation.

```go
// input contains 1,536 float32 values.
row := floats.NewQ8(input)
compact := floats.NewQ4(row.Len())
floats.Convert(compact, row)

fmt.Println(row.Cosine(compact))     // Similarity between the two encodings.
fmt.Println(compact.Quadrance(input)) // Sum of squared reconstruction errors.
```

## Batch Search

Encode the documents once and reuse the rows and scores for each query.

```go
// Each document and query has 768 dimensions.
rows := make([]floats.Q8, len(documents))
for i, doc := range documents {
    rows[i] = floats.NewQ8(doc)
}
scores := make([]float32, len(rows))

floats.CosineBatch(scores, rows, query)

best, highest := -1, float32(-2)
for i, score := range scores {
    if score > highest {
        best, highest = i, score
    }
}
fmt.Println(best)
```

`CosineBatch` computes the query norm once and each row's dot product and squared norm in one pass. A zero norm produces NaN, so the comparison skips that score. If no score is valid, `best` stays at −1.

For inner product search, call `floats.DotBatch(scores, rows, query)`. Quantization can change vector lengths, so the two rankings may differ even if you normalized the original documents. For a single row, `dot, norm2 := row.DotNorm(query)` gives you both the dot product and the row's squared length.

## Quantized Linear Layers

Each output of a linear layer is a dot product plus a bias. Store one Q4 vector per output and keep the input, bias and output in float32.

```go
func linear(dst []float32, weights []floats.Q4, input, bias []float32) {
    floats.DotBatch(dst, weights, input)
    for i := range weights {
        dst[i] += bias[i]
    }
}
```

The input length must match each weight row. Supply one bias and one output slot per row.

## GGML Tensors

If you already have a raw Q4_0 tensor, you can borrow its rows and pass them directly to `linear`. This example assumes consecutive rows with no padding between them.

```go
func borrowRows(raw []byte, dims int) []floats.Q4 {
    stride := floats.SizeQ4(dims)
    if stride == 0 || len(raw)%stride != 0 {
        panic("invalid Q4 tensor size")
    }

    rows := make([]floats.Q4, len(raw)/stride)
    for i := range rows {
        rows[i] = floats.NewQ4(dims, raw[i*stride:])
    }
    return rows
}
```

Each view borrows exactly one row. Keep the underlying bytes valid and unchanged while scoring. For Q8_0, use `Q8`, `SizeQ8` and `NewQ8`. For GGUF files, locate the tensor payload first. See the [GGML block layout](REFERENCE.md#ggml-block-layout) for scale encoding and nibble order.

## Benchmarks

Median time per vector for `CosineBatch` on 768-dimensional rows, measured on an AMD EPYC 9V74 with AVX-512, Linux amd64 and Go 1.27.5. The packed benchmark reuses 256 adjacent rows. The scattered scan visits 64 MiB of separately allocated rows in random order and constructs views in batches of 256.

| Format | Packed batch | Scattered scan | Heap allocations |
| --- | ---: | ---: | ---: |
| FP16 | 53.3 ns | 306.6 ns | 0 |
| Q8 | 141.8 ns | 273.8 ns | 0 |
| Q4 | 139.0 ns | 255.2 ns | 0 |

Run the [kelindar/bench](https://github.com/kelindar/bench) comparisons from the `bench` directory.

```sh
GOMAXPROCS=1 go run . -size 768 -bench CosineBatch -n
GOMAXPROCS=1 go run . -size 768 -bench DotBatch -n
```

See [search benchmarks](bench/search/README.md#comparison-with-v032) to reproduce the table, [accuracy and recall](bench/accuracy/README.md) to test your own embeddings, and the [benchmark guide](bench/README.md) for other operations.

## Documentation

- [Go API](https://pkg.go.dev/github.com/kelindar/floats) and [generic vector operations](REFERENCE.md#vector-operations)
- [Storage and ownership](REFERENCE.md#storage-and-ownership) and [binary serialization](REFERENCE.md#save-and-load-vectors)
- [Scalar conversions for Float4, Float8 and Float16](REFERENCE.md#scalars)
- [Building and testing](REFERENCE.md#implementation-and-validation)

## License

[MIT](LICENSE) © 2026 Roman Atachiants
