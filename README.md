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
| `v.All()` | Iterate over indexes and decoded values as `iter.Seq2[int, float32]` |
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

Use `All` to read values lazily, including a final odd FP4 element. Each MX
block reads its scale once. Keep the borrowed storage unchanged during
iteration. For a whole-vector calculation, use a SIMD method such as
`Sum` or `Dot32` when it fits.

```go
for i, value := range v.All() {
    if value < 0 {
        fmt.Println(i, value)
        break
    }
}
```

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

The [benchmark module](bench) uses [kelindar/bench](https://github.com/kelindar/bench)
and imports the checkout through `replace github.com/kelindar/floats => ..`.
It keeps the benchmarking dependencies out of the library.

```sh
cd bench
go run .                                 # save a local baseline in bench.gob
go run . -bench Dot32                    # compare and update matching rows
go run . -bench ScanDot32 -n             # leave the baseline untouched
go run . -bench Scalar/weights -n        # per-value conversion costs
go run . -bench All -n                   # compare iteration with indexed reads
go run -tags noasm . -file portable.gob  # separate portable baseline
```

Use `-samples` and `-duration` to control sampling. The default is 20 samples
of 10 ms. The `vs prev` column compares with saved data. The `vs ref` column
compares FP16 conversions with x448/float16 and `All` with `At`. A verdict
of `uncertain` means the measurements do not establish a difference or
equivalence. Scalar cases use 65,536 inputs. `ScanDot32` streams 32,768
distinct rows of 4,096 values against one query and reports time per scan.

### Vector timings

Median time per 4,096-element vector at commit `28e8563` on Linux amd64,
AMD EPYC 9V74, Go 1.27.5. A live comparison with commit `a08aaed` alternated 25 samples
of 6 ms per implementation using kelindar/bench v0.4.3. Each operation
used preallocated buffers and measured zero allocations. Inputs were
standard normal samples. `Scale` used a factor of −1 to keep repeated
iterations comparable.

| Method | FP4 | FP8 | FP16 | MXFP4 | MXFP8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Encode | 1.3 µs | 995.8 ns | 493.4 ns | 2.7 µs | 2.4 µs |
| Decode | 500.9 ns | 438.0 ns | 244.3 ns | 636.2 ns | 557.0 ns |
| Dot | 409.3 ns | 865.6 ns | 346.2 ns | 587.7 ns | 1.0 µs |
| Dot32 | 776.6 ns | 593.3 ns | 356.6 ns | 1.2 µs | 1.3 µs |
| Norm | 397.8 ns | 574.0 ns | 295.9 ns | 516.9 ns | 1.1 µs |
| Cosine | 1.2 µs | 1.3 µs | 583.6 ns | 1.1 µs | 1.6 µs |
| DistanceSquared | 560.5 ns | 991.7 ns | 382.5 ns | 2.9 µs | 2.6 µs |
| MinMax | 889.9 ns | 250.3 ns | 408.0 ns | 1.2 µs | 1.1 µs |
| Sum | 302.9 ns | 475.7 ns | 328.3 ns | 1.2 µs | 1.2 µs |
| Normalize | 1.3 µs | 1.1 µs | 869.6 ns | 1.8 µs | 2.1 µs |
| Scale | 184.5 ns | 2.4 µs | 539.2 ns | 3.8 µs | 3.2 µs |

The live comparison reported 30× higher throughput for FP4 `Scale`,
4.8× for FP4 `DistanceSquared`, 4× for FP8 `MinMax`, and 3.5× for MXFP8
`Cosine`. Results for several other methods were inconclusive. These
measurements describe this CPU and input size.

### Packed extrema and self-products

A follow-up run compared the new kernels directly with `28e8563` on the
same machine and inputs, using 100 alternating samples of 6 ms per
implementation. Each call allocated zero bytes.

| Operation | Median time | Throughput vs. `28e8563` |
| --- | ---: | ---: |
| FP4 MinMax | 161.6 ns | 4.5× |
| FP16 MinMax | 191.9 ns | 1.85× |
| FP4 Norm | 220.7 ns | Inconclusive |
| MXFP4 Norm | 437.2 ns | Inconclusive |
| MXFP8 Norm | 732.9 ns | 1.41× |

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
requires full region, function, line, branch and MC/DC coverage. LLVM
counts compound decisions for MC/DC. The harness rotates inputs through
vector lanes to verify mask selection. The Go tests exercise the generated
assembly separately.
