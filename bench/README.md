# Benchmarks

Benchmark labels ending in `32` identify float32 queries. The labels
for fused query scores are `DotNorm` and `ScanDotNorm`. `Cosine32`
measures `floats.Cosine(row, query)`.

See [accuracy and recall](accuracy/README.md) and [search throughput](search/README.md).

The [benchmark module](go.mod) uses [kelindar/bench](https://github.com/kelindar/bench)
and imports the checkout through `replace github.com/kelindar/floats => ..`.
It keeps the benchmarking dependencies out of the library.

```sh
cd bench  # from the repository root
go run .                                 # save a local baseline in bench.gob
go run . -bench Borrow -size 768 -n      # construct views over preallocated bytes
go run . -bench Dot32                    # compare and update matching rows
go run . -bench Dot -size 768 -n         # Dot and Dot32 at embedding length 768
go run . -bench Pair/ -size 1536 -n       # compressed vector pairs
go run . -bench QuadranceQuery -size 768 -n  # float32 queries
go run . -bench QuadranceTail -size 128 -n   # 127 dimensions, 31 after SIMD
go run . -bench Pair/Quadrance -size 768 -n  # mixed formats
go run . -bench CosineBatch -n           # compare with per-row Cosine32
go run . -bench DotBatch -n              # score up to 64 rows per call
go run . -bench Axpy -n                  # accumulate into float32
go run . -bench Equal -n                 # compare distinct rows with equal values
go run . -bench EncodeZero -n            # all-zero Q4 and Q8 blocks
go run . -bench EncodeNonfinite -n       # infinity in the last Q4 or Q8 block
go run . -bench Convert -n               # convert to and from FP16
go run . -bench DotNorm -size 768 -n   # fused versus separate dot products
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
uses a loop of SIMD Dot32 calls. `CosineBatch` uses a loop of Cosine32 calls.
See [search](search/README.md) for cached norm comparisons and batch sizes. `Equal` compares against an elementwise
loop using `At`. A verdict of `uncertain` means the measurements do not
establish a difference or
equivalence. Scalar cases use 65,536 inputs. Vector length defaults to
4,096. Use `-size` with a positive multiple of 32. Non-default lengths have
separate benchmark names to keep the baselines comparable. By default
`ScanDot32` streams 32,768 distinct rows of 4,096 values against one query
and reports time per scan. Longer rows reduce the row count to limit memory.
