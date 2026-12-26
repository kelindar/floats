# Vector search benchmarks

Run from `bench` on an idle CPU. Use `-mib` above its last-level cache
size. Each command replaces the output CSV and leaves `bench.gob` alone.

```sh
GOMAXPROCS=1 go run ./search -samples 13 -scans 7 -mib 64 -csv search/simd.csv
GOMAXPROCS=1 go run -tags noasm ./search -samples 5 -scans 3 -mib 64 -csv search/portable.csv
```

[SIMD](simd.csv) and [portable Go](portable.csv) measurements use
kelindar/bench on Linux amd64, AMD EPYC 9V74, Go 1.27.5. Each measurement
used one logical CPU with 32 MiB of last-level cache. The host was shared.
The CSV gives median time per vector and nearest-rank p95 of **sample
averages**, the largest sample at these sample counts. The tail indicates
timing variability. Use more samples for latency estimates.

- Hot operations repeat groups of 128 calls for at least 4 ms. Effective
  bandwidth counts inputs and outputs, including both operands for Dot.
  ToFP16 and FromFP16 use generic Convert with preallocated storage.
  Conversion rows were remeasured separately after grouping eight
  quantization blocks per call, with the same sample counts.
- Each scan visits distinct rows in a contiguous 64 MiB allocation.
  The rows repeat 64 Gaussian input patterns. DotBatch writes a score
  array. The other scans accumulate results into a scalar or pair.
  Effective bandwidth counts encoded bytes once including scales.
  It excludes row headers, the cached query and output scores.
- Rates use decimal GB/s. Allocations are per operation, meaning one
  hot call or one complete scan. All reported medians were zero.

## Existing FP formats

An independent paired check against `b0ad39a` linked both versions in
one binary and timed 256-call groups with thread CPU time. Across 23
samples of nine operations at four sizes, the median ratio of old
to new times was 1.005 for FP4, 0.999 for FP8 and 1.000 for FP16.
Eight cases initially measured over 10% lower throughput. All eight
measured within about 5% on a 97-sample repeat. The shared host makes
small differences inconclusive.

## 1,536-dimensional rows

Times in ns per vector. The last two rows use 64 MiB sequential scans.

| Operation | Q4 SIMD | Q4 portable | Q8 SIMD | Q8 portable |
| --- | ---: | ---: | ---: | ---: |
| Encode | 602 | 3,717 | 427 | 7,842 |
| Decode | 117 | 1,601 | 109 | 1,896 |
| Dot | 220 | 7,940 | 212 | 7,159 |
| Dot32 | 313 | 5,799 | 333 | 4,983 |
| DotNorm32 | 507 | 6,402 | 498 | 5,371 |
| Cosine32 | 499 | 6,901 | 631 | 6,480 |
| ScanDot32 | 472 | 6,419 | 294 | 5,249 |
| DotBatch | 410 | 6,571 | 303 | 4,738 |

Q4 DotBatch scored 2.44 million rows/s and Q8 scored 3.30 million.
The Q8 batch time includes length validation and a score write per row.
A plain Dot32 scan accumulating into one scalar was slightly faster.

On AVX-512, Q4 shares widened query lanes across two rows. With 64 hot
rows, 31 paired samples of `go run . -n -size 1536 -samples 31 -bench DotBatch/Q`
showed a 21% Q4 gain over a loop writing the same output. On a 64 MiB
scan, sharing query lanes hurt Q8. Two runs of 31 samples each gave
446–486 ns/row with paired rows and 256–257 ns/row processing rows
sequentially (thread CPU time). Q8 therefore streams one row at a time
within a single assembly call. The CSV and top-ten table include separate
reruns of the Q8 scans with this change.

## Scoring and selecting ten results

Prepare the [public data](../accuracy/README.md) first. With 60,000
rows per run and the first held-out query, the following commands
measure scoring and top-ten selection over 11 samples. The batch
version uses DotBatch with precomputed reciprocal norms. The other
version calls Cosine32 for each row. Cached norms and float32 dot
products can affect the order of close scores. Recall in the accuracy
report always uses Cosine32.

```sh
GOMAXPROCS=1 go run ./accuracy -scan -input "$work/glove.f32" -dims 100 -queries 128
GOMAXPROCS=1 go run ./accuracy -scan -input "$work/fashion.f32" -dims 784 -queries 128
```

| Format | GloVe batch | GloVe Cosine32 | Fashion batch | Fashion Cosine32 |
| --- | ---: | ---: | ---: | ---: |
| FP16 | 2.0 ms | 3.6 ms | 12.4 ms | 8.6 ms |
| FP8 | 1.6 ms | 4.0 ms | 11.9 ms | 12.2 ms |
| FP4 | 1.4 ms | 3.9 ms | 7.2 ms | 9.9 ms |
| Q4 | 1.6 ms | 5.6 ms | 10.3 ms | 20.6 ms |
| Q8 | 1.6 ms | 3.4 ms | 8.2 ms | 15.2 ms |
