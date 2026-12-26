# Benchmarks

The [benchmark module](go.mod) uses [kelindar/bench](https://github.com/kelindar/bench)
and imports the checkout through `replace github.com/kelindar/floats => ..`.
It keeps the benchmarking dependencies out of the library.

```sh
cd bench  # from the repository root
go run .                                 # save a local baseline in bench.gob
go run . -bench Dot32                    # compare and update matching rows
go run . -bench Dot -size 768 -n         # Dot and Dot32 at embedding length 768
go run . -bench ScanDot32 -n             # leave the baseline untouched
go run . -bench Scalar/weights -n        # per-value conversion costs
go run . -bench All -n                   # compare iteration with indexed reads
go run -tags noasm . -file portable.gob  # separate portable baseline
```

Use `-samples` and `-duration` to control sampling. The default is 20 samples
of 10 ms. The `vs prev` column compares with saved data. The `vs ref` column
compares FP16 conversions with x448/float16 and `All` with `At`. A verdict
of `uncertain` means the measurements do not establish a difference or
equivalence. Scalar cases use 65,536 inputs. Vector length defaults to
4,096. Use `-size` with a positive multiple of 32. Non-default lengths have
separate benchmark names to keep the baselines comparable. By default
`ScanDot32` streams 32,768 distinct rows of 4,096 values against one query
and reports time per scan. Longer rows reduce the row count to limit memory.

## Packed and MX dot products

Throughput relative to commit `88356d9` on an AMD EPYC 9V74 running
Linux amd64 and Go 1.27.5. Each comparison alternated the two builds on
one CPU using kelindar/bench v0.4.3, 150 samples of 22 ms per implementation
and pre-encoded standard normal inputs. All calls measured zero allocations.
The AVX2 column disables AVX-512 with `GODEBUG=cpu.avx512f=off`.

| Operation | 4,096 values | 4,096 values, AVX2 | 65,536 values |
| --- | ---: | ---: | ---: |
| FP4 Dot | 2.6× | 2.4× | 3.4× |
| FP4 Dot32 | +66% | Inconclusive | +75% |
| MXFP4 Dot | Inconclusive | +70% | 2.2× |
| MXFP4 Dot32 | +26% | Inconclusive | Inconclusive |
| MXFP8 Dot | Inconclusive | +21% | Inconclusive |
| MXFP8 Dot32 | +32% | Inconclusive | +30% |

At lengths 96 and 224 (three and seven MX blocks), all six comparisons
were inconclusive. A separate test of `x.Dot(x)` at length 4,096 used 110
samples of 15 ms per build. Throughput improved 73% for FP4 and 75% for
MXFP4. The MXFP8 self-product result was inconclusive.

A paired `ScanDot32` run compared the same 32,768 pre-encoded rows of
4,096 values against one query. Each format used 16 input patterns with
distinct row storage. The run alternated 40 samples of 80 ms per build
and measured zero allocations per scan.

| Format | Median time per scan | Throughput vs. `88356d9` |
| --- | ---: | ---: |
| FP4 | 11.5 ms | +75% |
| MXFP4 | 29.5 ms | +22% |
| MXFP8 | 37.0 ms | +26% |

The results depend on vector length and hardware. ARM64 correctness was
checked under QEMU. Native Apple Silicon throughput remains unmeasured.

## Earlier measurements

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
