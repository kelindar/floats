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
  Q rows for SIMD conversion, encoding and decoding and for portable
  Dot, Cosine, DistanceSquared and Norm were refreshed separately with
  the same sample counts.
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
| Encode | 432 | 4,734 | 319 | 5,752 |
| Decode | 90 | 1,766 | 70 | 1,851 |
| ToFP16 | 160 | 5,003 | 138 | 5,335 |
| FromFP16 | 512 | 5,927 | 424 | 6,924 |
| Dot | 179 | 2,755 | 113 | 2,180 |
| Norm | 143 | 1,297 | 120 | 1,697 |
| Cosine | 328 | 2,912 | 286 | 2,437 |
| DistanceSquared | 337 | 3,135 | 309 | 1,956 |
| Dot32 | 301 | 2,855 | 266 | 2,851 |
| DotNorm32 | 330 | 3,475 | 333 | 3,558 |
| Cosine32 | 428 | 3,778 | 550 | 3,628 |
| ScanDot32 | 337 | 2,093 | 265 | 2,258 |
| DotBatch | 254 | 1,674 | 191 | 2,036 |

The 64 MiB DotBatch scans scored 3.94 million Q4 and 5.24 million Q8
rows/s. Both numbers include validation and writing one score per row.
AVX2 and AVX-512 widen the query once for at least 32 rows of up to 3,072
elements. Aligning the stack buffer to 64 bytes keeps each vector load
within one cache line. For other sizes AVX-512 Q4 shares query registers across
two rows and Q8 processes one row at a time.

### Conversion and batch improvements

A paired comparison against `bf98b3b` used the same EPYC, 1,536
dimensions and median thread CPU time in ns per row. The two builds
alternated in one process. Conversion used 41 samples of 256-call
groups. Batch scans used 23 samples over 89,600 contiguous rows with
AVX-512 disabled (`GODEBUG=cpu.avx512f=off`). All measured operations
used zero allocations with preallocated buffers.

| Operation | Q4 before | Q4 after | Q8 before | Q8 after |
| --- | ---: | ---: | ---: | ---: |
| ToFP16 | 407 | 157 | 507 | 207 |
| FromFP16 | 737 | 532 | 683 | 472 |
| AVX2 DotBatch | 345 | 303 | 308 | 260 |

SIMD conversion rounds through float32 registers. An all-zero block
can write its canonical bytes immediately. An infinity or NaN now
marks only its block and the SIMD encoder continues with the next
block. Dense encoding times were within 1% in this comparison.

### Earlier paired comparison

A separate check linked `bf98b3b` and `85be242` into one process.
Times below are median thread CPU ns per 1,536-element vector on the same
EPYC. Each of 65 samples rotated the order of 256-call groups on seeded
Gaussian data (PCG 11, 12). The batch row used 17 samples of 89,600
contiguous rows, including score writes. These CPU times and the CSV's
elapsed times vary with load. Treat small differences as inconclusive.

| Operation | Q4 before | Q4 after | Q8 before | Q8 after |
| --- | ---: | ---: | ---: | ---: |
| Encode | 503 | 419 | 387 | 328 |
| Decode | 110 | 94 | 96 | 94 |
| Dot | 168 | 136 | 147 | 132 |
| Dot32 | 305 | 280 | 263 | 261 |
| DotNorm32 | 385 | 383 | 334 | 317 |
| Cosine | 369 | 306 | 305 | 278 |
| Cosine32 | 461 | 410 | 372 | 337 |
| Norm | 148 | 115 | 108 | 96 |
| DistanceSquared | 357 | 313 | 299 | 271 |
| Sum | 1,979 | 122 | 2,003 | 148 |
| MinMax | 3,784 | 138 | 3,870 | 152 |
| Normalize | 795 | 452 | 921 | 478 |
| Axpy | 3,536 | 132 | 3,180 | 101 |
| Scale | 123 | 37 | 111 | 35 |
| Equal | 4,291 | 63 | 2,565 | 73 |
| DotBatch | 293 | 233 | 260 | 204 |

Equal used separate buffers with identical bytes. Scale used a factor of
−1. The same batch comparison with the historical kernels at `b0ad39a`
measured 141 ns for LMFP4 and 211 ns for LMFP8. Q4 still trails that
four-bit kernel. Q8 was close to its eight-bit counterpart. Both Q
formats keep full float32 queries and accumulate in float64.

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
| FP16 | 2.1 ms | 3.6 ms | 14.1 ms | 8.9 ms |
| FP8 | 1.5 ms | 3.7 ms | 14.1 ms | 10.0 ms |
| FP4 | 1.3 ms | 4.2 ms | 6.2 ms | 8.4 ms |
| Q4 | 1.8 ms | 4.8 ms | 7.6 ms | 16.3 ms |
| Q8 | 1.9 ms | 5.0 ms | 6.4 ms | 14.3 ms |
