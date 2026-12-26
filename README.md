# Floats • Compressed vectors for Go

<p align="center">
    <img src="https://img.shields.io/github/go-mod/go-version/kelindar/floats" alt="Go version">
    <a href="https://pkg.go.dev/github.com/kelindar/floats"><img src="https://pkg.go.dev/badge/github.com/kelindar/floats.svg" alt="Go reference"></a>
</p>

A million 1,536-dimensional embeddings take 6.14 GB as `[]float32`. With
`floats.Q8` the same rows take 1.63 GB, or 864 MB with `floats.Q4`.
You can keep your query in float32 and search the compressed rows directly.

- **Vector operations.** Compute dot products, cosine similarity and distances, or compare vectors in different formats with `Dot` and `Cosine`.
- **Batch search.** Score a collection of rows without allocating a decompression buffer or storing a norm per row.
- **GGML compatibility.** Read Q4_0 and Q8_0 blocks directly from an existing byte slice.
- **SIMD.** The package selects kernels at runtime on amd64 and arm64 and falls back to portable Go. No cgo or external libraries required.

[Getting started](#getting-started) · [Choosing a format](#choosing-a-format) · [Batch search](#batch-search) · [GGML tensors](#ggml-tensors) · [Benchmarks](#benchmarks)

## Getting started

Install with Go 1.27 or later.

```sh
go get github.com/kelindar/floats
```

Start with a small vector in half precision. The constructor takes the number
of elements. `Encode` writes into the same storage each time you call it.

```go
package main

import (
    "fmt"

    "github.com/kelindar/floats"
)

func main() {
    v := floats.NewFP16(3)
    v.Encode([]float32{3, 4, 0})

    query := []float32{1, 0, 0}
    fmt.Println(len(v.Bytes()))  // 6 bytes
    fmt.Println(v.Dot(query))    // 3
    fmt.Println(v.Cosine(query)) // 0.6
}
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
row := floats.NewQ8(len(input))
row.Encode(input)

compact := floats.NewQ4(row.Len())
floats.Convert(compact, row)
fmt.Println(row.Cosine(compact)) // Compare the two compressed versions.
```

## Batch search

Suppose you have a collection of document embeddings and want the closest
document for each query. Encode the documents once and allocate one score
per document.

```go
// documents is a [][]float32 with 768 values per document.
rows := make([]floats.Q8, len(documents))
for i, doc := range documents {
    rows[i] = floats.NewQ8(len(doc))
    rows[i].Encode(doc)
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

The following scans use one Go worker on an Intel Core i7-13700K with
AVX2, Windows amd64 and Go 1.27.0. Each scan reads 64 MiB of encoded
rows with 768 values per row and a float32 query. Times are medians
of three scans, in nanoseconds per row. Both batch operations reported
zero allocations per scan.

| Format | DotBatch (AVX2) | DotBatch (Go) | CosineBatch (AVX2) | CosineBatch (Go) |
| --- | ---: | ---: | ---: | ---: |
| Q8 | 110 | 607 | 136 | 433 |
| Q4 | 103 | 530 | 129 | 466 |
| FP16 | 75 | 309 | 138 | 569 |
| FP8 | 86 | 313 | 158 | 563 |
| FP4 | 57 | 338 | 143 | 625 |

Run the same comparison on your machine with `GOMAXPROCS=1`.

```sh
cd bench
go run ./search -samples 7 -scans 3 -mib 64 -csv native-local.csv
go run -tags noasm ./search -samples 7 -scans 3 -mib 64 -csv portable-local.csv
```

See [search benchmarks](bench/search/README.md) for other dimensions and
[the benchmark guide](bench/README.md) for individual operations.

## Reference

- [Go API](https://pkg.go.dev/github.com/kelindar/floats) and [vector operations](REFERENCE.md#vector-operations)
- [GGML block layout](REFERENCE.md#ggml-block-layout) and [saving and loading vectors](REFERENCE.md#save-and-load-vectors)
- [Scalar arithmetic with Float4, Float8 and Float16](REFERENCE.md#scalars)
- [Building and testing](REFERENCE.md#implementation-and-validation) and [migration](REFERENCE.md#migration)
