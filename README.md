# floats

Store numbers in 4, 8 or 16 bits and compute dot products, distances and
cosine similarity directly on compressed vectors. Use `Float4`, `Float8` or
`Float16` for a single number.

Requires Go 1.27 or later. The generated assembly ships with the package.

```sh
go get github.com/kelindar/floats
```

## Quick start

Encode a vector once. Use `Dot32` to score it against a `[]float32` query
or `Dot` to compare two vectors of the same type.

```go
package main

import (
    "fmt"

    "github.com/kelindar/floats"
)

func main() {
    weights := []float32{1, -2, 6}
    query := []float32{2, 1, 0.5}

    v := floats.NewFP4(len(weights))
    v.Encode(weights)

    fmt.Println(v.Dot32(query)) // 3
    fmt.Println(v.Dot(v))       // 41
    fmt.Println(len(v.Bytes())) // 2
}
```

## Choose a vector

Start with `FP16` for the most precision. Try `FP8` to halve the storage.
`FP4` packs two values per byte, but its largest finite magnitude is 6.

Use `MXFP4` or `MXFP8` when the range of values varies across the vector.
Each block of 32 values shares one scale byte. For example, `FP4` rounds 8
down to 6, while `MXFP4` can represent 8 using a block scale of 2.

Try `LMFP4` or `LMFP8` for dense embeddings with roughly Gaussian
coordinates. They share one float32 scale across the entire row. Each
coordinate selects a value from a fixed nonuniform table. These two
formats are specific to this library. For sparse data or blocks at very
different magnitudes, compare MX first.

| Vector | Layout | Allocate | Borrow bytes | Storage size | Bytes per 32 values |
| --- | --- | --- | --- | --- | ---: |
| `FP16` | IEEE 754 binary16 | `NewFP16(n)` | `NewFP16(n, buf)` | `SizeFP16(n)` | 64 |
| `FP8` | E4M3FN | `NewFP8(n)` | `NewFP8(n, buf)` | `SizeFP8(n)` | 32 |
| `FP4` | E2M1 | `NewFP4(n)` | `NewFP4(n, buf)` | `SizeFP4(n)` | 16 |
| `MXFP8` | E4M3FN + E8M0 | `NewMXFP8(n)` | `NewMXFP8(n, buf)` | `SizeMXFP8(n)` | 33 |
| `MXFP4` | E2M1 + E8M0 | `NewMXFP4(n)` | `NewMXFP4(n, buf)` | `SizeMXFP4(n)` | 17 |
| `LMFP8` | 256 Lloyd-Max levels + float32 | `NewLMFP8(n)` | `NewLMFP8(n, buf)` | `SizeLMFP8(n)` | 36 |
| `LMFP4` | 16 Lloyd-Max levels + float32 | `NewLMFP4(n)` | `NewLMFP4(n, buf)` | `SizeLMFP4(n)` | 20 |

The last column shows a complete 32-element vector. LM adds four bytes
**once per vector**. At 1,536 dimensions LMFP4 uses 772 bytes and LMFP8
uses 1,540 bytes.

**`n` counts values.** MX lengths must be multiples of `floats.MXBlockSize`
(32). If needed, pad both the vector and the query with zeros.

```go
var weights, query [floats.MXBlockSize]float32
weights[0], weights[1] = 8, -4
query[0] = 0.5

v := floats.NewMXFP4(len(weights))
v.Encode(weights[:])
fmt.Println(v.At(0))           // 8
fmt.Println(v.Dot32(query[:])) // 4
```

### Dense embeddings with Lloyd-Max

```go
values := []float32{0.23, -0.8, 0.15, 0.7, -0.4}
query := []float32{0.31, -0.6, 0.20, 0.8, -0.5}
buf := make([]byte, floats.SizeLMFP4(len(values)))
row := floats.NewLMFP4(len(values), buf)
row.Encode(values)
fmt.Println(len(buf)) // 7 bytes for five indices and one scale
fmt.Println(row.Cosine32(query))
```

On [32,768 Gaussian embeddings](bench/accuracy/LM.md) with 1,536
dimensions and 256 float32 queries, LMFP4 achieved **83.09% Recall@10**
and LMFP8 **98.75%**. MXFP4 and MXFP8 reached 81.84% and 94.96%.
On sparse vectors, LMFP4 can lose substantial accuracy because a
nonzero scale gives no exact zero level. Test your own rows with the
[accuracy benchmark](bench/accuracy/LM.md).

## Vector operations

All seven types share these methods. The computations below allocate no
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

### Score and combine rows

Use `DotBatch` to score a collection of same-format vectors against one
query. Keep the running total in float32 with `Axpy` and convert the
result to a storage format when you need it.

```go
rows := []floats.FP4{floats.NewFP4(3), floats.NewFP4(3)}
rows[0].Encode([]float32{1, -2, 6})
rows[1].Encode([]float32{0, 2, 1})
scores := make([]float32, len(rows))
floats.DotBatch(scores, rows, []float32{2, 1, 0.5})
fmt.Println(scores) // [3 2.5]

total := make([]float32, 3)
for i, row := range rows {
    row.Axpy(total, scores[i])
}
fmt.Println(total) // [3 -1 20.5]
```

`floats.Convert(dst, src)` converts between any two equal-length vectors.
To widen a row, allocate `dst := floats.NewFP16(rows[0].Len())` once
and call `floats.Convert(dst, rows[0])`. Different formats round through float32 one block at a time. Matching
formats copy the original bits. Use disjoint buffers. Both `Convert` and
`DotBatch` accept type parameters constrained by `floats.Vector`.

### Read and update elements

Use `All` to read values lazily. You can stop as soon as you find a match.

```go
for i, value := range v.All() {
    if value < 0 {
        fmt.Println(i, value)
        break
    }
}
```

`FP4`, `FP8` and `FP16` also support `v.Set(i, value)`. MX values share a
scale, so update a whole block with `Encode`. Calling `Scale` on an MX vector
recomputes the scale of each block.

LM vectors share one signed scale. `v.Scale(factor)` changes only that
float32 value, in constant time. Update the whole vector with `Encode`
to choose a new scale and indices. When converting **to** LM, `Convert`
makes one pass for the scale and another to pack the indices.

Invalid indices, mismatched lengths, short destinations, invalid storage
and `MinMax` on an empty vector panic. Methods check lengths before writing.

## Allocate or borrow storage

The optional buffer replaces the former `Wrap` constructors. Existing
one-argument calls still work. If you pass a constructor as a function
value, its type now includes `...[]byte`, as in `func(int, ...[]byte) floats.FP4`.

Omit the buffer for a zero-filled vector. Pass one `[]byte` to use existing
storage without allocating, copying or clearing it. Each constructor
borrows exactly the prefix reported by its size function. Extra bytes
stay outside the view, so rows can share a larger buffer.

```go
const n = 768
stride := floats.SizeMXFP4(n) // 408 bytes, including 24 scales
buf := make([]byte, 2*stride)
first := floats.NewMXFP4(n, buf)
second := floats.NewMXFP4(n, buf[stride:])
```

Lengths must be nonnegative, MX lengths must be multiples of 32, and
the byte count must fit in an `int`. Both size functions and constructors
panic on invalid lengths. Constructors also panic on a short buffer or
more than one buffer. An explicit `nil` has length zero.

Assigning a vector shares its storage. Writes through either view change
the same data. Use `v.Clone()` for an independent copy, including scales.

`v.Slice(start, end)` borrows a range of elements. FP8, FP16 and LMFP8 accept any
valid range. A nonempty FP4 or LMFP4 range must start on an even index and end on
an even index or at `v.Len()`. MX bounds must both be multiples of 32.
Invalid ranges panic.

An LM slice borrows the parent scale. A nonempty partial view can be
read and its index bytes can be edited directly. `Encode`, `Scale` and
using it as a `Convert` destination panic before writing because replacing
the scale would also change values outside the range. Use
`part := row.Slice(start, end).Clone()` for an independently writable
row. A whole-row slice keeps the parent's write permissions.

```go
data := []byte{0xc2, 0x07}
v := floats.NewFP4(3, data) // [1, -2, 6]
v.Set(0, -1)
fmt.Printf("% x\n", data) // ca 07
```

- **FP4** stores the even index in the low four bits of each byte. An odd
  length leaves the final high four bits unused. Reads ignore them and
  `Encode` clears them. `Bytes()` exposes the backing bytes.
- **FP8** uses one byte per element. **FP16** uses two bytes in native
  order. For typed slices use `floats.FP8(values8)` or `floats.FP16(values16)`.
  On amd64 and arm64, FP16 accepts any byte offset. On other architectures
  align FP16 to two bytes. Other formats require no alignment.
- **MXFP4 and MXFP8** store all payload bytes followed by all scale
  bytes, matching `MarshalBinary`. For separate buffers, use
  `floats.MXFP4{Data: data, Scales: scales}` or the equivalent MXFP8
  literal. Supply one E8M0 scale per 16 MXFP4 or 32 MXFP8 payload bytes.
- **LMFP4 and LMFP8** store `ceil(n/2)` or `n` index bytes followed by one
  little-endian float32 scale. LMFP4 uses the same nibble order and padding
  rules as FP4. Both accept unaligned buffers and odd lengths. `Bytes()`
  exposes the indices. Keep the original buffer to access the last four
  bytes of the borrowed prefix directly. Each row needs its own scale.

Keep the buffer valid for the lifetime of every view. Finish using all
views before unmapping memory or returning a buffer to a pool. Only use
read operations on a read-only mapping.

Keep data, scales and float32 buffers disjoint. Concurrent reads are safe.
Synchronize writes, including writes to adjacent FP4 elements that share a
byte. Leave storage unchanged while iterating.

`Equal` compares decoded float32 values, so signed zeros compare equal
and NaNs compare unequal. `EqualBits` also checks the length, MX or LM scales
and any unused high nibble. Identical NaN encodings compare equal by bits.

## Save and load vectors

`Bytes()` returns a writable view of the payload only. Use `MarshalBinary`
to save an independent copy or `AppendBinary(dst)` to reuse buffer capacity.
`UnmarshalBinary` copies its input and leaves the receiver unchanged on
a length error. The caller supplies the type and message boundary.

| Type | Binary encoding |
| --- | --- |
| FP4 | Little-endian uint64 element count followed by all packed bytes |
| FP8 | Raw bytes |
| FP16 | Little-endian binary16 words |
| MXFP4, MXFP8 | All data bytes followed by all scale bytes |
| LMFP4 | Little-endian uint64 element count, packed indices, little-endian float32 scale |
| LMFP8 | Indices followed by the little-endian float32 scale |

For LMFP4, validate the count and pass the bytes after the eight-byte
header to `NewLMFP4`. For LMFP8, pass the complete message to `NewLMFP8`
with `n = len(message) - 4`. The size helpers count storage only.

The FP4 count and MX array ordering are package serialization conventions.
For zero-copy access to serialized FP4, validate the element count and
pass `buf[8:]` to `NewFP4(n, buf[8:])`. `SizeFP4(n)` excludes that header.
FP16 can borrow serialized words directly on little-endian machines.
Use `UnmarshalBinary` for little-endian decoding on big-endian machines.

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

## Performance

The package uses AVX2 with F16C on amd64 and NEON on arm64, including Apple Silicon.
It falls back to portable Go on other CPUs or when you build with `-tags noasm`.

[Benchmark results and commands](bench/README.md) cover single vectors and scans
of 32,768 rows. [Testing and coverage](testdata/coverage/README.md) explains how
to run the fuzz tests and check Go and SIMD coverage.

[Search benchmarks](bench/search/results.csv) compare SIMD and portable Go
against `5f57a34` at 384, 768, 1536 and 3072 dimensions. The scan cases
read at least 64 MiB of encoded data per pass. See the
[benchmark guide](bench/README.md) for reproduction commands and timing caveats.

Against float64 sums of decoded values in `TestSearch` on amd64 with AVX-512,
the largest observed errors across these dimensions were 8.67e−8 for the dot
divided by the product of lengths, 1.24e−7 relative for the squared norm
and 1.09e−8 absolute for cosine. This measures arithmetic after quantization.

<details>
<summary>Lloyd-Max codebooks and scaling</summary>

The [committed tables](lm_tables.go) define the meaning of every LM
index. The [generator](testdata/lloyd/main.go) computes Gaussian cell
means in float64, mirrors the positive half and stops when the largest
centroid update is below `1e-12`. Run `go generate ./...` to reproduce
the tables and gocc kernels. Encoding uses float32 midpoints and chooses
the lower index on ties, including zero. The AVX-512 encoder uses a
polynomial to locate a candidate midpoint, then compares the normalized
input against the original table to resolve the index exactly.

The scale is the larger of RMS and the absolute peak divided by 5.5
for LMFP4 or 4.6 for LMFP8. The peak guard limits the effect of outliers
without an iterative search. The smallest nonzero scale is the smallest
positive float32. At the top of the float32 range the stored multiplier
is reduced if a rounded peak would overflow. An all-zero row has zero
scale and cleared indices. A NaN or infinity on input clears the indices
and marks the whole row with a NaN scale.

LM dot products apply scales after accumulation. Cosine cancels the
magnitudes while preserving signs. Tiny scales use decoded rounding when
subnormals are possible. Distance subtracts decoded values before squaring.
AVX-512 looks up LMFP4 in one register. With VBMI, decode scales the
16 centroids once before unpacking the indices. LMFP8 decode and search
use byte lookups for 64 values at a time when VBMI is available and
the 16-element SIMD prefix is a multiple of 64. Otherwise the AVX-512
path folds the symmetric table into eight registers and restores signs
after lookup. AVX2 and ARM64 NEON have separate kernels.
See [timings and scan bandwidth](bench/search/LM.md).

</details>

<details>
<summary>SIMD kernels and assembly generation</summary>

- On amd64 with AVX-512F, BW, VNNI and FMA, FP4 and MXFP4 `Dot` use byte dot products. FP4 `Dot32` can process 16 values per lookup. MX `Dot32` uses eight float64 lanes. FP8 and FP16 `Dot` and `Dot32` use 16 float32 lanes.
- On arm64 with the dot product extension, FP4 and MXFP4 `Dot` use NEON `SDOT`.

The [gocc](https://github.com/kelindar/gocc) kernels accelerate `Axpy`,
`Equal`, cross-format `Convert`, and `DotBatch` on both architectures.
For lengths divisible by 32, four rows share each query load. Remaining
rows use `Dot32`. FP4 cosine computes the dot product and both sums of
squares in one pass. FP16 to FP4 compares binary16 values directly with the seven rounding midpoints. Short tails and unsupported CPUs use Go fallbacks.

The fused methods expand each block once and accumulate the dot and squares
in SIMD lanes. On AVX-512, `DotNorm32` expresses FP4, FP8 and FP16 values
as whole multiples of their smallest positive value. This preserves tiny
query products and lets the kernel check only for large exponents before
switching to float64. `Cosine32` also checks for tiny queries before squaring.

MX applies the shared scale to the block dot and its square
to the block sum of squares. MX `Dot32` still widens queries and reduces
each block separately to preserve summation order. This extra work can
outweigh bandwidth savings. On AVX-512, FP4's integer `Dot` is fast enough
that separate `Dot32` and `Dot` calls can beat `DotNorm32` on hot rows.

Packed and MX dot products operate directly on compressed storage. FP4 values are multiples of ½, so `Dot` can sum their products in integer quarter units. The SIMD kernels widen or flush their accumulators before they overflow. MX products apply the scales in float64. MX `Normalize` combines the block scale and inverse norm before rounding to float32, so even values that overflow during `Decode` can be normalized. If the first FP4 `Dot32` reduction produces a nonfinite result, it retries with compensated float64 summation so large products can cancel before rounding. Vector reductions return float32 and their last bits can depend on the order of summation.

Scalar binary16 decoding uses a 256 KiB lookup table. Float4 arithmetic uses 1,040 bytes of tables. The generated assembly is included. To regenerate both targets, install Clang and llvm-objdump (tested with LLVM 19) and run `go generate ./...`. The directives pin [gocc](https://github.com/kelindar/gocc) v0.4.0.

</details>

<details>
<summary>OCP MX scale encoding</summary>

The OCP MX formats use E2M1 for MXFP4 and E4M3FN for MXFP8. E8M0 scale byte `e` represents `2^(e-127)`, including `0x00` for `2^-127`. The reserved byte `0xff` marks a NaN block.

For a finite nonzero block of 32 values, start with the exponent
`max(-127, floor(log2(maxAbs)) - emax)`, where `emax` is 2 for E2M1
and 8 for E4M3FN. This is the starting point from
[OCP MX v1.0, section 6.3](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf).
The encoder then doubles that scale when the peak divided by the scale
exceeds **7.25 for MXFP4** or **464 for MXFP8**. At equality it keeps
the smaller scale. For peaks at or above `2^127` it also keeps the smaller
scale so that decoding a finite input cannot overflow float32.

This policy allows some clipping to preserve small values. In MXFP8, 464
is halfway between 448 and the next available value at double the scale,
480. In MXFP4, moving to the larger scale too soon loses precision near
zero. Values round to nearest with ties to even and saturate at the format
limit. An all-zero block gets scale byte zero. Any nonfinite input sets
the scale to `0xff` and clears the payload.

The policy changes which bytes `Encode` chooses for some inputs. It leaves
the storage layout and the meaning of existing bytes unchanged.

</details>

### MX accuracy and search

On 32,768 synthetic 1,536-dimensional Gaussian vectors with 256 float32
queries, the new scale policy gave the following results against exact
cosine search. The baseline is the floor rule in commit `1477994`.

| Format | Relative L2 before → after | Recall@10 before → after |
| --- | ---: | ---: |
| MXFP4 | 11.797% → 11.264% | 81.68% → 81.84% |
| MXFP8 | 3.121% → 2.645% | 94.45% → 94.96% |

Recall depends on the dataset. On real food review embeddings, MXFP4
Recall@10 fell from 96.6% to 96.2% even as its reconstruction error fell.
See [accuracy and recall](bench/accuracy/README.md) for reproducible tests
on your own embeddings and [MX performance](bench/search/MX.md) for SIMD,
portable Go and large sequential scans.

<details>
<summary>Migrating from the slice API</summary>

- Replace `Packed4` and `View4` with `FP4` and `NewFP4(n, buf)`. Use `Encode` and `Decode` directly instead of packing intermediate scalar slices.
- Replace `Quantize` and `Dequantize` with `Encode` and `Decode` on MX vectors.
- Move package-level slice operations onto the vector. For example, `floats.Dot32(x, q)` becomes `x.Dot32(q)`. `Scale` now mutates the receiver.
- Replace generic `New[T]` with the appropriate scalar constructor. Raw-bit constructors now use `FromBits4`, `FromBits8`, and `FromBits16`.

</details>
