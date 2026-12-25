# floats

Low-precision scalars and vectors for Go 1.27. Choose a storage format at construction and use the same methods for encoding, similarity search, and math. Builds use the Go toolchain alone.

```go
package main

import (
    "fmt"

    "github.com/kelindar/floats"
)

func main() {
    var weights, query [32]float32
    weights[0], weights[1], query[0] = 8, -4, 0.5

    v := floats.NewMXFP4(len(weights))
    v.Encode(weights[:])
    fmt.Println(v.Dot32(query[:])) // 4
    fmt.Println(v.Dot(v))          // 80

    var unit [32]float32
    v.Normalize(unit[:])
}
```

## Choose a vector

The number in a type name is the element precision. Constructor arguments count elements.

| Type | Allocate | Wrap existing storage | Bytes per 32 values |
| --- | --- | --- | ---: |
| `FP4` | `NewFP4(n)` | `WrapFP4(data, n)` | 16 |
| `FP8` | `NewFP8(n)` | `WrapFP8(data)` | 32 |
| `FP16` | `NewFP16(n)` | `WrapFP16(words)` | 64 |
| `MXFP4` | `NewMXFP4(n)` | `WrapMXFP4(data, scales)` | 17 |
| `MXFP8` | `NewMXFP8(n)` | `WrapMXFP8(data, scales)` | 33 |

`New` constructors allocate zero-filled storage. `Wrap` constructors borrow existing storage without copying. Assigning a vector also shares its storage. Wrapping and all vector operations are allocation-free with caller-provided buffers. Concurrent reads are safe. Synchronize writes to shared storage.

- **FP4** stores two E2M1 values per byte, even indices in the low nibble. `WrapFP4` uses the first `(n+1)/2` bytes of a `[]byte`. An odd final element leaves the high nibble unused. Reads ignore it and `Encode` clears it. `Bytes()` exposes the backing bytes.
- **FP8** wraps `[]byte` and **FP16** wraps native `[]uint16` words. For typed slices, convert directly with `floats.FP8(values8)` or `floats.FP16(values16)`. Both vector types support indexing and slicing. Use `encoding/binary` to specify byte order for serialized FP16.
- **MXFP4** and **MXFP8** have distinct types and store separate `Data []byte` and `Scales []floats.E8M0` slices. Each scale covers exactly `floats.MXBlockSize` (32) elements. Lengths must be multiples of 32. Pad both operands with zeros when necessary.

```go
data := []byte{0xc2, 0x07}
v := floats.WrapFP4(data, 3)             // [1, -2, 6]
fmt.Println(v.At(1))                    // -2
fmt.Println(v.Dot32([]float32{2, 1, .5})) // 3
v.Set(0, -1)
fmt.Printf("% x\n", data)               // ca 07
```

## Methods shared by all five vectors

| Call | Behavior |
| --- | --- |
| `v.Len()` | Number of logical elements |
| `v.At(i)` | Read a float32 value, including any block scale |
| `v.Encode(src)` | Overwrite the vector from exactly `v.Len()` float32 values |
| `v.Decode(dst)` | Write float32 values into the first `v.Len()` slots |
| `v.Dot(other)` | Inner product with a vector of the same concrete type |
| `v.Dot32(query)` | Inner product with a float32 slice |
| `v.Cosine(other)` | Cosine similarity, or NaN for a zero norm |
| `v.DistanceSquared(other)` | Sum of squared differences |
| `v.Norm()` | Euclidean length |
| `v.Sum()` | Sum of all elements |
| `v.MinMax()` | Both extrema, preserving signed zeros. Any NaN gives two NaNs |
| `v.Normalize(dst)` | Write a float32 unit vector or zeros for a zero vector |
| `v.Scale(factor)` | Multiply in place, rounding back to the storage format |

`FP4`, `FP8`, and `FP16` also provide `Set(i, value)` for float32 writes. MX values share a scale. Use `Encode` to replace an MX vector or wrap a single block to update it. MX `Scale` recomputes each block's scale.

Length mismatches, short destinations, invalid indices, invalid storage, and `MinMax` on an empty vector panic. Methods validate lengths before writing and retain no input or output buffers. Keep payloads, scales, and float32 buffers disjoint. Two FP4 elements share a byte, so adjacent writes can race.

## Scalars

| Type | Constructor | Layout | Largest finite magnitude | Smallest positive |
| --- | --- | --- | ---: | ---: |
| `Float4` | `New4(x)` | E2M1 | 6 | 2⁻¹ |
| `Float8` | `New8(x)` | E4M3FN | 448 | 2⁻⁹ |
| `Float16` | `New16(x)` | IEEE 754 binary16 | 65504 | 2⁻²⁴ |

```go
x := floats.New16(1.5)
fmt.Println(x.Mul(floats.New16(2))) // 3
fmt.Printf("%04x\n", x.Bits())       // 3e00
fmt.Println(floats.FromBits16(0x3e00).Float32()) // 1.5
```

Use `FromBits4`, `FromBits8`, or `FromBits16` to interpret raw bits. A Go cast sets raw bits. Use constructors for numeric conversion. Methods include `Add`, `Sub`, `Mul`, `Div`, `Neg`, `Abs`, `Sqrt`, `Signbit`, `IsZero`, `IsNormal`, `IsFinite`, `IsNaN`, and `IsInf`. Float16 also provides `IsQuietNaN`.

Conversions preserve signed zero and round to nearest with ties to even. FP4 and FP8 saturate on overflow. FP4 converts NaN to signed zero. FP8 preserves the NaN sign. FP16 overflows to infinity and quiets signaling NaNs.

## Microscaling

The OCP MX formats use E2M1 for MXFP4 and E4M3FN for MXFP8. E8M0 scale byte `e` represents `2^(e-127)`, including `0x00` for `2^-127`. The reserved byte `0xff` marks a NaN block.

For a nonzero finite block, the scale exponent is `max(-127, floor(log2(maxAbs)) - emax)`, where `emax` is 2 for E2M1 and 8 for E4M3FN. Values divided by the scale round to nearest with ties to even and saturate at the format limit. This implementation chooses scale byte zero for an all-zero block. Any nonfinite input sets the block scale to `0xff` and clears its payload.

## Implementation

The package selects AVX2 with F16C on supported amd64 CPUs and NEON on arm64, including Apple Silicon. Portable Go handles other CPUs, scalar tails and builds with `-tags noasm`. Packed and MX dot products operate directly on compressed storage. MX products apply the scales in float64. Vector reductions return float32 and their last bits can depend on the order of summation.

Scalar binary16 decoding uses a 256 KiB lookup table. Float4 arithmetic uses 1,040 bytes of tables. The generated assembly is included. To regenerate both targets, install Clang and llvm-objdump (tested with LLVM 19) and run `go generate ./...`. The directives pin [gocc](https://github.com/kelindar/gocc) v0.4.0.

## Migrating from the slice API

- Replace `Packed4` and `View4` with `FP4` and `WrapFP4`. Use `Encode` and `Decode` directly instead of packing intermediate scalar slices.
- Replace `Quantize` and `Dequantize` with `Encode` and `Decode` on MX vectors.
- Move package-level slice operations onto the vector. For example, `floats.Dot32(x, q)` becomes `x.Dot32(q)`. `Scale` now mutates the receiver.
- Replace generic `New[T]` with the appropriate scalar constructor. Raw-bit constructors now use `FromBits4`, `FromBits8`, and `FromBits16`.

## Benchmarks

Medians of three 100 ms runs on Linux amd64, AMD EPYC 9V74, Go 1.27.5. Each vector contains 4,096 Gaussian samples. Storage and inputs are prepared outside the timed loop. Each measured operation reported zero allocations. Times are nanoseconds per vector.

| Method | FP4 | FP8 | FP16 | MXFP4 | MXFP8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Encode | 1390 | 1217 | 411 | 2808 | 2826 |
| Decode | 510.2 | 732.9 | 220.3 | 565 | 909.9 |
| Dot | 373.1 | 1328 | 267 | 662 | 2406 |
| Dot32 | 685.9 | 801.5 | 276.7 | 1744 | 2011 |
| Norm | 379.7 | 731.1 | 250.8 | 805.4 | 2128 |
| Cosine | 1331 | 1556 | 513.7 | 1868 | 5965 |
| DistanceSquared | 2218 | 1435 | 349.2 | 3090 | 3185 |
| MinMax | 847.1 | 1025 | 401.2 | 1111 | 1297 |
| Sum | 1431 | 603.4 | 310.7 | 1437 | 1788 |
| Normalize | 5050 | 1736 | 457.5 | 5346 | 5741 |
| Scale | 6893 | 2492 | 391.7 | 7132 | 8280 |

For the same inputs, looping over x448/float16 v0.8.4 took 12718 ns to encode and 10093 ns to decode. In a separate packed benchmark, direct FP4 Dot was 28.9× faster and Dot32 was 7.3× faster than unpacking random nibbles into reusable buffers before computing the dot product.

### Scalar conversion

Each iteration converts 65,536 precomputed values. Times are nanoseconds per element. Decoding uses the encoded values except for the random bits case, which samples binary16 patterns directly.

| Inputs | New16 | x448 encode | Float32 | x448 decode |
| --- | ---: | ---: | ---: | ---: |
| Gaussian weights (σ = 0.02) | 2.04 | 6.47 | 0.42 | 2.34 |
| Uniform [−1, 1) | 2.01 | 7.17 | 0.42 | 2.35 |
| 90% zeros | 1.74 | 3.48 | 0.46 | 2.42 |
| Small Gaussian values and random bits | 2.85 | 9.52 | 0.42 | 10.39 |
| Random bits | 6.50 | 10.84 | 0.71 | 3.24 |

### Reproduce

```sh
go test ./...
go test -tags noasm ./...
go test -run '^$' -bench 'Vectors|Packed|Inputs' -benchmem -benchtime=100ms -count=3
go test -tags noasm -run '^$' -bench 'Vectors|Packed|Inputs' -benchmem -benchtime=100ms -count=3
```

### Coverage and fuzzing

Run the Go coverage check on amd64 with AVX2 and F16C. It fails on any
uncovered Go statement in either the native or the `noasm` build.

```sh
bash testdata/coverage/go.sh
go test -race ./...
for target in Scalar Vectors VectorConversion MX; do
    go test -run '^$' -fuzz "^Fuzz${target}$" -fuzztime=30s .
    go test -tags noasm -run '^$' -fuzz "^Fuzz${target}$" -fuzztime=30s .
done
```

The repository's Go MC/DC checker instruments explicit Boolean expressions
in the native package using a temporary Go overlay. It runs the suite with
normal CPU detection, then with AVX2 and F16C separately disabled. Go may
warn about the F16C flag, which is handled by `golang.org/x/sys/cpu`.
Each condition needs two observations where it changes the decision and all
other conditions evaluated in both observations agree. A dash marks a
short-circuited operand. The report prints both observations per condition.
The checker handles up to four operands per decision. Implicit range loops
and type switches are outside this Boolean measure.

Run the SIMD source check with matching Clang, llvm-profdata, llvm-cov and
compiler-rt profiling libraries (tested with LLVM 19) on each architecture.

```sh
bash testdata/coverage/kernels.sh
# Cross-check from Linux with an AArch64 cross toolchain and QEMU
QEMU_LD_PREFIX=/usr/aarch64-linux-gnu RUNNER=qemu-aarch64 \
    bash testdata/coverage/kernels.sh --target=aarch64-linux-gnu
```

This builds both gocc C translation units with LLVM instrumentation and
requires full line, function and MC/DC coverage. LLVM counts compound
decisions for MC/DC. Clang 19 reports four missed false branches for vector
conditional expressions in `narrow.h` and `mx.c` even when both values
occur in a single vector. The harness rotates inputs to check both outcomes
at every lane. The Go tests exercise the generated assembly separately.
