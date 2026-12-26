# floats

Store and search compressed vectors in Go. Compare two compressed rows
or score raw GGML tensor blocks against a float32 query without allocating
a decompression buffer.

Requires Go 1.27 or later. The generated assembly ships with the package.
No cgo, GGML installation or native runtime library is required.

```sh
go get github.com/kelindar/floats
```

## Quick start

```go
package main

import (
    "fmt"

    "github.com/kelindar/floats"
)

func main() {
    var input, query, decoded [32]float32
    input[0], input[16] = -8, 3
    query[0], query[16] = 1, 2

    v := floats.NewQ4(len(input))
    v.Encode(input[:])
    v.Decode(decoded[:])
    fmt.Println(decoded[0], decoded[16]) // -8 3
    fmt.Println(v.Dot32(query[:]))       // -2
    fmt.Println(len(v.Bytes()))          // 18
}
```

## Choose a vector

| Type | Representation | Length | Storage in bytes | Bytes at 1,536 |
| --- | --- | --- | --- | ---: |
| `FP4` | E2M1 | Any | ⌈n / 2⌉ | 768 |
| `FP8` | E4M3FN | Any | n | 1,536 |
| `FP16` | IEEE 754 binary16 | Any | 2n | 3,072 |
| `Q4` | GGML Q4_0 | Multiple of 32 | (n / 32) × 18 | 864 |
| `Q8` | GGML Q8_0 | Multiple of 32 | (n / 32) × 34 | 1,632 |

Start with **Q8** for dense embeddings or **Q4** when storage dominates.
Both adapt to local changes in magnitude. Use **FP16** for higher precision
or **FP8** and **FP4** for unscaled floating-point data. The FP formats
allow single-element updates with `Set`. FP4 packs consecutive elements
low nibble first. Values below 0.25 in magnitude round to zero.

## Borrow raw GGML tensors

Given a contiguous row-major tensor payload in `raw`, use the constructor
matching its GGML type. The caller supplies the dimensions and locates
the tensor bytes. This package does not parse GGUF files.

```go
const n = 1536
row := floats.NewQ4(n, raw)
score := row.Dot32(query)

stride := floats.SizeQ8(n)
buf := make([]byte, 2*stride)
first := floats.NewQ8(n, buf)
second := floats.NewQ8(n, buf[stride:])
first.Encode(input)
floats.Convert(second, first) // bitwise copy
```

Every format has `NewX(n, src ...[]byte)` and `SizeX(n)`. Omit the buffer
for newly allocated zero values. Supply one buffer to borrow its required
prefix without copying or clearing it. Negative lengths, incomplete Q
blocks, size overflow, short buffers and multiple buffers panic. Zero
length is valid. To pad an input, explicitly append zeros to the next
multiple of `floats.QBlockSize` (32) and pad every query the same way.

- Assignment, `Bytes()` and `Slice(start, end)` share storage. Mutations
  are visible through all views. Keep external memory mapped and valid
  while any view exists. Avoid concurrent writes and writes to read-only
  mappings. Use `Clone()` for an independent copy.
- Q views accept any byte offset. Both slice bounds are element indexes
  divisible by 32. Re-encoding a slice changes only its own blocks.
  FP8 and FP16 accept any valid bounds. Nonempty FP4 slices start at an
  even index and end at an even index or the vector length.
- FP16 views use native word order. Unaligned FP16 access is supported
  on amd64 and arm64. Elsewhere provide two-byte alignment.

### GGML block layout

Each Q block starts with a little-endian binary16 scale. The next block
follows immediately, with no header or padding. Scales cost 0.5 bits per
element, giving 4.5 bits for Q4 and 8.5 for Q8.

**Q4_0** uses the first signed value with maximum absolute magnitude
and divides it by −8. Each of the next 16 bytes stores element `i` in
the low nibble and `i+16` in the high nibble. Decode as
`scale * (code - 8)`. The encoder adds 8.5 to each normalized value,
truncates and caps at 15. An encoded zero block has scale −0 and
sixteen `0x88` bytes.

**Q8_0** divides the absolute maximum by 127 and stores 32 signed bytes.
Decode as `scale * code`. Halfway cases round away from zero. An encoded
zero block is all zeros. Borrowed data may also contain −128.

Both encoders multiply by the reciprocal of the original float32 scale
before rounding the stored scale to binary16. A zero scale uses a zero
reciprocal. Half underflow and overflow preserve the reference's signed
zero and infinity, including NaNs when zero codes multiply infinity.
Where upstream integer conversion can be undefined, an overflowing
reciprocal is treated as zero and any NaN or infinity in the input
marks its block with scale `0x7e00` and a cleared payload.

The [interoperability tests](testdata/ggml/README.md) pin GGML
[`1b7fc2e968acd728a254926a97e673ce375e0942`](https://github.com/ggml-org/ggml/tree/1b7fc2e968acd728a254926a97e673ce375e0942).
They compare packed bytes with the deterministic C reference encoders
and verify decoding in both directions. Optimized GGML Q8 encoders may
choose different bytes at ties.

## Vector operations

All five types share these methods. The computations below allocate no
memory when you supply the buffers. Pairwise operations require equal lengths.

| Task | Method | Result |
| --- | --- | --- |
| Read | `v.Len()`, `v.At(i)` | Element count or decoded `float32` value |
| Iterate | `v.All()` | Index and decoded value as `iter.Seq2[int, float32]` |
| Encode | `v.Encode(src)` | Overwrites the vector from exactly `v.Len()` float32 values |
| Decode | `v.Decode(dst)` | Writes the first `v.Len()` slots of a `[]float32` |
| Dot product | `v.Dot(other)`, `v.Dot32(query)` | Inner product with the same vector type or a `[]float32` |
| Dot and squared norm | `v.DotNorm32(query)` | Returns `v·query` and `v·v` in one pass |
| Similarity | `v.Cosine(other)`, `v.Cosine32(query)` | Cosine similarity, or NaN if either norm is zero |
| Distance | `v.DistanceSquared(other)` | Sum of squared differences |
| Magnitude | `v.Norm()` | Euclidean length |
| Summation | `v.Sum()` | Sum of all values |
| Extrema | `v.MinMax()` | Minimum and maximum, preserving signed zeros. Any NaN gives two NaNs |
| Normalize | `v.Normalize(dst)` | Writes a unit vector to `[]float32`, or zeros for a zero vector |
| Accumulate | `v.Axpy(dst, alpha)` | Adds `alpha * v.At(i)` to each entry of an equal-length `[]float32` |
| Compare | `v.Equal(other)`, `v.EqualBits(other)` | Compare decoded values or exact storage of the same type |
| Rescale | `v.Scale(factor)` | Multiplies in place and rounds to the storage format |

### Search with a float32 query

Use `row.Cosine32(query)` for a single comparison. For a scan, compute
the query length once and reuse it for every row. This example takes
equal-length rows and a preallocated `scores` slice.

```go
var q2 float64
for _, v := range query {
    q2 += float64(v) * float64(v)
}
qnorm := math.Sqrt(q2)
for i, row := range rows {
    dot, x2 := row.DotNorm32(query)
    scores[i] = float32(float64(dot) / (math.Sqrt(float64(x2)) * qnorm))
}
```

Both methods read compressed values directly. Unequal lengths panic.
A zero norm gives NaN for cosine. The example assumes ordinary finite
inputs. If a dot product or squared norm could overflow or underflow
float32, use `Cosine32` to keep the intermediate range and clamp the
result to [−1, 1]. Reduction order can change the last bits relative to
`Dot32` and `Dot`. For unit vectors, use `Dot32` or `DotBatch` directly.

### Batch search

```go
// raw contains count consecutive Q4_0 rows of n elements.
rows := make([]floats.Q4, count)
stride := floats.SizeQ4(n)
for i := range rows {
    rows[i] = floats.NewQ4(n, raw[i*stride:])
}
scores := make([]float32, count)
floats.DotBatch(scores, rows, query)
```

Reuse the rows and scores for subsequent queries. `DotBatch` validates
all lengths before writing. Keep query, scores and encoded storage
disjoint. `floats.Convert(dst, src)` accepts all five formats with equal
lengths and separate storage. It preserves bits for the same format.
On SIMD hardware, conversions between FP16 and Q4 or Q8 round through
float32 in registers, without a temporary vector.

For Q vectors, change elements by encoding complete blocks. `Scale`
multiplies each stored scale, including its sign, and rounds once to
binary16. Codes stay unchanged. This permits negative Q8 scales. A very
large factor may overflow a scale, and a very small one can zero it.
Invalid indexes, mismatched lengths, short destinations and `MinMax`
on empty vectors panic.

## Save and load vectors

`Bytes()` exposes the raw storage. `MarshalBinary()` makes a copy and
`AppendBinary(dst)` can reuse capacity. `UnmarshalBinary` copies its
input and leaves the receiver unchanged on invalid length. The caller
supplies the type and message boundary.

| Format | Binary encoding |
| --- | --- |
| Q4, Q8 | Raw GGML blocks including the interleaved scales |
| FP4 | Little-endian uint64 element count followed by packed bytes |
| FP8 | Raw bytes |
| FP16 | Little-endian binary16 words |

`SizeFP4` excludes the count. For zero-copy FP4 access, validate the
count and pass the bytes after the first eight to `NewFP4`. Use
`UnmarshalBinary` to load FP16 on big-endian machines.

## Scalars

Use a constructor for numeric conversion. Use `FromBits` or cast an integer
to a scalar type when you already have the encoded bits.

```go
x := floats.New16(1.5)
fmt.Println(x.Mul(floats.New16(2)))              // 3
fmt.Printf("%04x\n", x.Bits())                   // 3e00
fmt.Println(floats.FromBits16(0x3e00).Float32()) // 1.5
```

| Type | From float32 | From bits | Largest finite magnitude | Smallest positive |
| --- | --- | --- | ---: | ---: |
| `Float4` | `New4(x)` | `FromBits4(b)` | 6 | 2⁻¹ |
| `Float8` | `New8(x)` | `FromBits8(b)` | 448 | 2⁻⁹ |
| `Float16` | `New16(x)` | `FromBits16(b)` | 65,504 | 2⁻²⁴ |

All three support `Add`, `Sub`, `Mul`, `Div`, `Neg`, `Abs`, `Sqrt`, `Signbit`,
`IsZero`, `IsNormal`, `IsFinite`, `IsNaN` and `IsInf`. `Float16` also provides
`IsQuietNaN`.

Conversions preserve signed zero and round to nearest with ties to even.
FP4 and FP8 saturate on overflow. FP4 maps NaN to signed zero. FP8 preserves
the NaN sign. FP16 overflows to infinity and quiets signaling NaNs.

## Accuracy and throughput

Recall@10 against exhaustive search with float32 queries, using 60,000
GloVe words, 667 unique food-review candidates and 60,000 Fashion-MNIST
images. GloVe uses 128 padded dimensions and Fashion-MNIST uses 800.

| Format | GloVe | OpenAI food reviews | Fashion-MNIST |
| --- | ---: | ---: | ---: |
| FP16 | 100.00% | 100.00% | 100.00% |
| FP8 | 96.64% | 99.30% | 96.88% |
| FP4 | 74.92% | 0.90% | 16.88% |
| Q4 | 91.17% | 97.00% | 93.59% |
| Q8 | 99.38% | 99.80% | 99.53% |

Unscaled FP4 rounded all food embeddings to zero. See the [accuracy
report](bench/accuracy/README.md) for dataset preparation, reconstruction
errors, other recall cutoffs and benchmark-only scaled references.

Median nanoseconds per 1,536-element row on one AMD EPYC 9V74 logical
CPU with AVX-512 and Go 1.27.5. The first five measurements use hot
buffers. DotBatch scans 64 MiB. All measured operations used zero
allocations with preallocated buffers.

| Format | Encode | Decode | Dot | Dot32 | Cosine32 | DotBatch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 | 133 | 78 | 94 | 80 | 180 | 351 |
| FP8 | 347 | 153 | 255 | 158 | 245 | 343 |
| FP4 | 323 | 136 | 35 | 122 | 209 | 240 |
| Q4 | 432 | 90 | 179 | 301 | 428 | 254 |
| Q8 | 319 | 70 | 113 | 266 | 550 | 191 |

The shared host produced variable timings. See the [search report](bench/search/README.md)
for portable results, bandwidth, sample variability and top-ten scans.
The [benchmark module](bench/README.md) uses kelindar/bench.

## Implementation and validation

The Q kernels use AVX2 and F16C on amd64, wider lanes on supported
AVX-512 processors, and NEON with optional signed dot products on arm64.
Mixed search keeps queries in float32 and accumulates in float64.
Compressed dot products use signed integer products with block scales.
For batches of at least 32 rows up to 3,072 dimensions, AVX2 or AVX-512
widens the query once into a cache-line-aligned stack buffer. It then
streams Q4 and Q8 rows sequentially. Smaller batches and longer queries
widen query lanes as needed.
The portable Go path is available with `-tags noasm`.

```sh
go test ./...
go test -tags noasm ./...
go test -race ./...
go vet ./...
(cd bench && go test ./...)
```

Run `go generate ./...` with Clang and LLVM 19 to regenerate the committed
assembly using gocc v0.4.0. See [coverage and fuzzing](testdata/coverage/README.md)
for architecture-specific checks.

## Migration

This release removes MXFP4, MXFP8, LMFP4 and LMFP8. Decode existing
data with the previous version (`b0ad39a`), pad if necessary, and
re-encode with `NewQ4` or `NewQ8`. Prefer original float32 data when
available to avoid compounding quantization error. Rebuild cached norms
and update row strides. Existing FP4, FP8 and FP16 data needs no migration.
