# Benchmarks

For Lloyd-Max, see [accuracy and scale selection](accuracy/LM.md) and
[performance across seven formats](search/LM.md).

For MX formats, see [reconstruction and retrieval accuracy](accuracy/README.md)
and [SIMD and portable performance](search/MX.md).

The [benchmark module](go.mod) uses [kelindar/bench](https://github.com/kelindar/bench)
and imports the checkout through `replace github.com/kelindar/floats => ..`.
It keeps the benchmarking dependencies out of the library.

```sh
cd bench  # from the repository root
go run .                                 # save a local baseline in bench.gob
go run . -bench Borrow -size 768 -n      # construct views over preallocated bytes
go run . -bench Dot32                    # compare and update matching rows
go run . -bench Dot -size 768 -n         # Dot and Dot32 at embedding length 768
go run . -bench DotBatch -n              # score up to 64 rows per call
go run . -bench Axpy -n                  # accumulate into float32
go run . -bench Equal -n                 # compare distinct rows with equal values
go run . -bench Convert -n               # convert to and from FP16
go run . -bench DotNorm32 -size 768 -n   # fused versus separate dot products
go run . -bench ScanDot32 -n             # leave the baseline untouched
go run . -bench Scalar/weights -n        # per-value conversion costs
go run . -bench All -n                   # compare iteration with indexed reads
go run -tags noasm . -file portable.gob  # separate portable baseline
```

`Borrow` times direct calls to `NewFP4(n, buf)` and its four counterparts.
The same buffer, sized with `SizeFP16(n)` to fit all five layouts, is allocated
before timing. Each constructor borrows its required prefix. The timer covers
groups of 128 calls and reports per-call results. Expect zero allocations in
the `allocs/op` column.

Use `-samples` and `-duration` to control sampling. The default is 20 samples
of 10 ms. The `vs prev` column compares with saved data. The `vs ref` column
compares FP16 conversions with x448/float16 and `All` with `At`. For `Axpy`, the
reference decodes into reusable scratch and then updates the destination.
`Convert` uses separate Decode and Encode calls as its reference. `DotBatch`
uses a loop of SIMD Dot32 calls. `Equal` compares against an elementwise
loop using `At`. A verdict of `uncertain` means the measurements do not
establish a difference or
equivalence. Scalar cases use 65,536 inputs. Vector length defaults to
4,096. Use `-size` with a positive multiple of 32. Non-default lengths have
separate benchmark names to keep the baselines comparable. By default
`ScanDot32` streams 32,768 distinct rows of 4,096 values against one query
and reports time per scan. Longer rows reduce the row count to limit memory.

## Vector search

[Search benchmarks](search) cover the five original formats by default at 384, 768, 1,536 and
3,072 dimensions. Run from the repository root. The CSV reports median
nanoseconds per vector, vectors/s, effective GB/s and allocations/op.
Each invocation writes a fresh CSV and leaves `bench.gob` alone.

```sh
cd bench
go run ./search -lm -csv /tmp/all-seven.csv  # includes batch scoring
go run ./search -csv /tmp/simd.csv
go run -tags noasm ./search -csv /tmp/portable.csv
```

Use `-samples` for repeated calls on hot inputs, `-scans` for sequential
passes and `-mib` for the minimum encoded dataset size. Set `-mib` above
your last-level cache. Each hot sample runs groups of 128 calls for at
least 4 ms. A scan visits every row once with one float32 query and
accumulates the results. The rows occupy distinct slices of contiguous
storage and repeat 64 standard normal patterns. Setup, encoding the scan
dataset and allocating buffers happen outside the timer.

- Hot bandwidth counts both operands or the input and output of a conversion.
  Scans count the encoded dataset once, including MX scale bytes. These
  are useful bytes divided by elapsed time, in decimal GB/s. Repeated
  reads, slice headers and the cached query are excluded from scan bandwidth.
- One operation means a single vector call in hot benchmarks and a full
  pass in scans. The console reports operations/s. The CSV converts both
  to vectors/s.
- For the prior implementation, `-tags baseline` computes `DotNorm32` via
  `x.Dot32(q)` and `x.Dot(x)`. For `Cosine32` it also sums squared query
  values in float64 on every call. The fused implementation keeps more
  precision before division. Results can differ by rounding.

### Reproducing the comparison

From the repository root on Linux, choose an available CPU for `taskset`.
Use the same CPU, data and sample counts for all four runs.

```sh
tmp=$(mktemp -d)
git archive 5f57a34 | tar -x -C "$tmp"
cp -R bench/search "$tmp/bench/"
run_search() {
  (cd "$1/bench" && go build -buildvcs=false -tags "$2" -o "$tmp/run" ./search) || return 1
  GOMAXPROCS=1 taskset -c 2 "$tmp/run" -samples 7 -scans 3 -mib 64 -csv "$tmp/$3.csv"
}
run_search "$tmp" baseline oldsimd
run_search "$PWD" '' newsimd
run_search "$tmp" baseline,noasm oldportable
run_search "$PWD" noasm newportable
```

### Paired comparisons

Use the main benchmark command to alternate `row.DotNorm32(q)` with
`row.Dot32(q)` and `row.Dot(row)` on identical inputs in the same process.
Each hot iteration times 128 calls. The scan uses 32,768 separate rows at
4,096 dimensions, at least 64 MiB even for FP4. Setup is outside the timer.

```sh
cd bench
go build -o /tmp/floats-bench .
for n in 384 768 1536 3072; do
  GOMAXPROCS=1 taskset -c 2 /tmp/floats-bench -n -bench DotNorm32 -size "$n" -samples 51 -duration 5ms
done
GOMAXPROCS=1 taskset -c 1 /tmp/floats-bench -n -bench ScanDotNorm32 -size 4096 -samples 21 -duration 5ms
```

The table shows throughput gains over the two calls on the EPYC host
described below. A dash means kelindar/bench found the comparison
inconclusive. No paired case showed a statistically significant slowdown.

| Format | 384 | 768 | 1536 | 3072 | 4096 scan |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP4 | — | — | — | — | — |
| FP8 | +77% | +73% | +77% | +80% | +53% |
| FP16 | +29% | +35% | +44% | +43% | — |
| MXFP4 | — | — | +18% | +15% | +21% |
| MXFP8 | +46% | +57% | — | — | +53% |

### Search results

[All 220 cases](search/results.csv) ran on an AMD EPYC 9V74 (Linux amd64)
with 32 MiB L3 and Go 1.27.5. Each run used CPU 2, seven hot samples
and three scan samples, with at least 64 MiB of encoded rows per scan.
Every case reported a median of zero allocations per operation.
The runs were sequential on a shared host. Even unchanged operations
varied between runs, so use the medians as observations.

Median nanoseconds for one hot `DotNorm32` on a 768-dimensional vector

| Format | Prior portable | Current portable | Prior SIMD | Current SIMD |
| --- | ---: | ---: | ---: | ---: |
| FP4 | 2368.9 | 1702.0 | 97.7 | 91.7 |
| FP8 | 1569.2 | 1444.2 | 224.0 | 117.8 |
| FP16 | 1736.6 | 1131.8 | 159.0 | 89.1 |
| MXFP4 | 5900.0 | 1433.6 | 241.5 | 196.4 |
| MXFP8 | 3739.1 | 1751.5 | 313.1 | 238.9 |

Sequential SIMD scans at 768 dimensions, in millions of vectors/s.
The last column gives effective bandwidth for the current fused dot
and squared norm.

| Format | Dot32 | Prior DotNorm32 | Current DotNorm32 | Cosine32 | DotNorm32 GB/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP4 | 11.56 | 8.71 | 8.28 | 5.22 | 3.18 |
| FP8 | 9.11 | 4.85 | 7.01 | 6.03 | 5.38 |
| FP16 | 5.42 | 6.19 | 5.13 | 4.21 | 7.88 |
| MXFP4 | 4.13 | 3.60 | 4.39 | 2.71 | 1.79 |
| MXFP8 | 3.76 | 2.69 | 4.77 | 2.78 | 3.77 |

On this host the unpaired 768-element hot medians favored the fused call
in all five formats. Streaming FP4 took 5–10% longer across these four
dimensions, and FP16 was slower at 768 and 3072. The largest outlier on
hot rows was FP4 at 3072 (616 ns fused versus 302 ns separate). The paired
run at that length measured 303 ns fused and found the difference
inconclusive. Use the paired benchmark above to check a deployment CPU.

The cosine comparison includes recomputing the query length each time.
For callers who cache that length, the `ScanDotNorm32` columns are the
relevant comparison.

A CPU profile of 3.5 million alternating pairs of hot 768-element MXFP4
and MXFP8 `Dot32` calls put 1.29 of 1.36 sampled seconds in `mxDot32Wide`.
The generated code widens the query to float64, reduces the lanes to one
dot per block and applies one shared scale. Grouping four block reductions
did not reliably improve throughput. The fused methods instead keep partial
sums in lanes across blocks and reduce once per row.

## SIMD operations

At 4,096 elements on an AMD EPYC 9V74 (Linux amd64, Go 1.27.5), paired
runs against `c5b3176` measured the following throughput changes. Each
implementation ran 95 samples of 10 ms on one CPU with pre-encoded
standard normal inputs. All rows reported zero allocations.

| Operation | Time per call | Throughput change |
| --- | ---: | ---: |
| FP4 Cosine | 196 ns | +70% |
| FP8 Dot | 529 ns | +44% |
| FP8 Dot32 | 422 ns | +33% |
| FP16 Dot | 300 ns | Inconclusive |
| FP16 Dot32 | 281 ns | Inconclusive |
| MXFP4 Dot32 | 803 ns | Inconclusive |
| MXFP8 Dot32 | 1.0 µs | Inconclusive |

On the same CPU, `Axpy` used zero allocations and beat a separate decode
and update loop at 4,096 elements (50 samples of 8 ms, factor 0.125).

| Format | Time per call | Throughput relative to two passes |
| --- | ---: | ---: |
| FP4 | 567 ns | 6.6× |
| FP8 | 600 ns | 4.7× |
| FP16 | 205 ns | 13× |
| MXFP4 | 661 ns | 5.7× |
| MXFP8 | 728 ns | 4.9× |

Batch gains depend on format and row length. At 64 rows of 4,096 elements,
40 samples of 8 ms showed 14% higher throughput for FP4 and 15% for MXFP8
relative to calling `Dot32` per row. FP8, FP16 and MXFP4 were inconclusive.
Run the same commands on your target CPU. ARM64 correctness was checked
under emulation, which cannot predict Apple Silicon throughput.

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
