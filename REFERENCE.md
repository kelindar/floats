# floats reference

## Storage and ownership

Every format has a generic constructor and a size helper. For example,
`SizeFP16(n)` gives the required byte count for all four calls below.

| Call | Storage | Initial contents |
| --- | --- | --- |
| `NewFP16(n)` | New | Zeros |
| `NewFP16(n, buf)` | Borrowed | Existing bytes, unchanged |
| `NewFP16(values)` | New | Encoded float32 values |
| `NewFP16(values, buf)` | Borrowed | Overwritten with encoded values |

The first argument is an `int` or a `[]float32`. For a slice, the length
is inferred and encoding uses the same rounding as `v.Encode(values)`.
The input values are never retained. Keep them disjoint from the output
buffer. Only the required prefix of the buffer is used.

For an empty input, pass `0` or `[]float32(nil)`. Untyped `nil` cannot
determine the input type. When storing a constructor as a function without
an expected signature, use `makeRow := floats.NewFP16[int]` or
`encodeRow := floats.NewFP16[[]float32]`.

Negative lengths, incomplete Q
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
| Dot product | `v.Dot(y)` | Inner product with any vector or a `[]float32` |
| Dot and squared norm | `v.DotNorm(y)` | Returns `v·y` and `v·v` in one pass |
| Similarity | `v.Cosine(y)` | Cosine similarity, or NaN if either norm is zero |
| Squared Euclidean distance | `v.Quadrance(y)` | Sum of squared differences, also called squared L2 distance |
| Magnitude | `v.Norm()` | Euclidean length |
| Summation | `v.Sum()` | Sum of all values |
| Extrema | `v.MinMax()` | Minimum and maximum, preserving signed zeros. Any NaN gives two NaNs |
| Normalize | `v.Normalize(dst)` | Writes a unit vector to `[]float32`, or zeros for a zero vector |
| Accumulate | `v.Axpy(dst, alpha)` | Adds `alpha * v.At(i)` to each entry of an equal-length `[]float32` |
| Compare | `v.Equal(other)` | Compare decoded values of the same type |
| Rescale | `v.Scale(factor)` | Multiplies in place and rounds to the storage format |

### Choosing a scoring operation

`Dot`, `DotNorm`, `Cosine` and `Quadrance` accept any of the five vector types or a
`[]float32` as the right operand. The argument type selects the implementation.

```go
// row is Q4, other is Q8 and query is []float32 of the same length.
score := row.Cosine(query)
cross := row.Cosine(other)
dot, norm2 := row.DotNorm(query)
d2 := row.Quadrance(other)
```

Q4 and Q8 can be paired in either order. Their dot and cosine kernels accumulate
integer products directly from each block and apply its scales once.
`x.DotNorm(y)` always reports the squared norm of `x`. Float32 queries
retain their full precision.

Same-format FP dot and cosine also use specialized kernels. Mixed pairs
involving an FP format and compressed `DotNorm` with an FP operand use
SIMD float64 sums for groups of 32 and Go for the remainder.
Mixed-format and float32-query squared distances subtract coordinates in
float64 before squaring, preserving small differences between large values.
They use SIMD for complete groups of 32 on supported CPUs and portable Go
for the tail. Same-format distances use the existing specialized kernels.
All paths read both inputs directly without allocating a decoded vector.

When writing generic Go code, use the package functions. Go interfaces
cannot declare methods with their own type parameters.

```go
func score[X, Y floats.Vector](x X, y Y) float32 {
    return floats.Cosine(x, y)
}
```

### Batch search

Reuse the borrowed views and scores for subsequent queries. The rows
may also live in unrelated buffers. Keep their storage valid and
unchanged during scoring. Both batch functions work with all five
formats, validate all lengths before writing and panic on a short
destination or dimension mismatch. Only the first `len(rows)` scores
are written. Keep scores separate from query and row storage.

- `CosineBatch` computes the query norm once and fuses the dot product
  and squared norm for each row. It needs no cached norms, extra row
  metadata or decompression buffers.
- `DotBatch` computes plain dot products. Use it for inner product
  search or when the stored vectors and query already have unit norm.
  Quantization can change vector lengths.
- `row.DotNorm(query)` returns the dot product and squared row norm
  together for custom scoring. Both outputs round to float32. The cosine
  APIs keep wider intermediates for extreme inputs.

### Conversion and mutation

`floats.Convert(dst, src)` accepts all five formats with equal lengths
and separate storage. It preserves bits for the same format.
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
fmt.Println(floats.New16(x.Float32() * 2))       // 3
fmt.Printf("%04x\n", x.Bits())                   // 3e00
fmt.Println(floats.FromBits16(0x3e00).Float32()) // 1.5
```

| Type | From float32 | From bits | Largest finite magnitude | Smallest positive |
| --- | --- | --- | ---: | ---: |
| `Float4` | `New4(x)` | `FromBits4(b)` | 6 | 2⁻¹ |
| `Float8` | `New8(x)` | `FromBits8(b)` | 448 | 2⁻⁹ |
| `Float16` | `New16(x)` | `FromBits16(b)` | 65,504 | 2⁻²⁴ |

All three support `Neg`, `Abs`, `Signbit`,
`IsZero`, `IsFinite`, `IsNaN` and `IsInf`.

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

| Format | Encode | Decode | Dot (same type) | Dot (float32) | Cosine (float32) | DotBatch |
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
On amd64, Q4 and Q8 widen queries of up to 4,096 dimensions once into
an aligned stack buffer for at least 16 cosine rows or 32 dot rows.
`CosineBatch` scores the first row separately to compute the query norm.
From 128 dimensions, both prepared batch loops prefetch the next row
when it isn't adjacent. The dense AVX-512 cosine loop processes four blocks
per iteration. If a Q8 row begins with a zero scale, the prepared cosine
loop skips blocks with either sign of zero. Smaller batches and longer
queries widen query lanes as needed, sharing them across two Q8 rows
for cosine. The portable Q8 encoder tracks only the absolute maximum
and clears all-zero blocks directly. See the [Q8 benchmarks](bench/search/README.md#q8-block-sparsity).
On supported AVX-512 CPUs, FP16 encodes 16 floats per conversion.
FP8 rounds 16 lanes at once and FP4 packs two such groups into 16 bytes.
Each encoder processes the longest possible AVX-512 prefix, then uses
AVX2 for remaining groups of eight and scalar conversion for up to seven
values. For example, FP4 encodes 784 elements as 768 with AVX-512 and
16 with AVX2.
See [encoding and storage measurements](bench/search/README.md#encoding-and-storage).
For whole groups of 32, FP16 cosine uses float32 FMA reductions with
a float64 fallback for extreme inputs. Batch scoring checks the
query range once for the remaining rows and prefetches nonadjacent rows.
See [scan measurements](bench/search/README.md#comparison-with-v010).
The portable Go path is available with `-tags noasm`.

```sh
go test ./...
go test -tags noasm ./...
go test -race ./...
go vet ./...
(cd bench && go test ./...)
```

### Internal packages

The root package owns the public types, storage views, validation, CPU
selection and tails. Each internal package can be tested directly with
`go test ./internal/<name>`. The only Go dependency between them is
`ggml` importing `half` to read and write block scales.

| Package | Responsibility |
| --- | --- |
| [internal/half](internal/half) | IEEE binary16 conversion |
| [internal/ocp](internal/ocp) | E2M1 and E4M3FN conversion |
| [internal/ggml](internal/ggml) | Portable Q4_0 and Q8_0 codecs, iteration and reductions |
| [internal/fpsimd](internal/fpsimd) | FP4, FP8 and FP16 SIMD kernels |
| [internal/qsimd](internal/qsimd) | GGML SIMD kernels and mixed pairs that share the same unpacking code |

The SIMD packages keep their gocc directives, C sources and generated
assembly together. Each imports only `unsafe` in production.

Run `go generate ./internal/fpsimd` or `go generate ./internal/qsimd` with
Clang and LLVM 19 and gocc v0.4.0. Changes to the shared vector headers in
[internal/csrc](internal/csrc) require regenerating both with
`go generate ./...`. See [coverage and fuzzing](testdata/coverage/README.md)
for architecture-specific checks.

## Migration

Replace `v.DistanceSquared(y)` with `v.Quadrance(y)`. Use `v.Quadrance[Q8]`
for a method value taking a Q8 operand or `v.Quadrance[[]float32]`
for a query. Replace interfaces requiring `DistanceSquared(V) float32`
with a `floats.Vector` constraint and call `floats.Quadrance(x, y)`.
Use a typed nil slice for empty inputs.

For scalar arithmetic, convert with `Float32()` and use Go operators in
place of `Add`, `Sub`, `Mul` and `Div`. To replace `x.Sqrt()` on a Float16,
use `floats.New16(float32(math.Sqrt(float64(x.Float32()))))`.

For exact storage equality between vectors of the same type, replace
`x.EqualBits(y)` with `x.Len() == y.Len() && bytes.Equal(x.Bytes(), y.Bytes())`.
Check the length because odd and even FP4 vectors can share identical bytes.

For the former scalar `IsNormal` check, use `x.IsFinite()` and compare
`x.Abs().Bits()` against the minimum normal encoding (at least 2 for
Float4, 8 for Float8, or 1024 for Float16). The former Float16
`IsQuietNaN` check is `x.Bits() & 0x7e00 == 0x7e00`.

Replace `x.Dot32(q)`, `x.DotNorm32(q)` and `x.Cosine32(q)` with
`x.Dot(q)`, `x.DotNorm(q)` and `x.Cosine(q)`. Calls with two vectors of
the same type keep their spelling. Use typed empty slices such as
`[]float32(nil)` for type inference. Method values need an explicit
operand type, for example `x.Cosine[[]float32]`. Replace interfaces
requiring a fixed scoring method with `floats.Vector` constraints and
`floats.Dot(x, y)`, `floats.DotNorm(x, y)` or `floats.Cosine(x, y)`.
Batch signatures and stored bytes are unchanged.

This release removes MXFP4, MXFP8, LMFP4 and LMFP8. Decode existing
data with the previous version (`b0ad39a`), pad if necessary, and
re-encode with `NewQ4` or `NewQ8`. Prefer original float32 data when
available to avoid compounding quantization error. Rebuild cached norms
and update row strides. Existing FP4, FP8 and FP16 data needs no migration.
