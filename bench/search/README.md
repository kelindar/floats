# Vector search benchmarks

The archived CSVs label `Quadrance` as `DistanceSquared`.
Benchmark labels ending in `32` identify float32 queries. The labels
for fused query scores are `DotNorm` and `ScanDotNorm`. `Cosine32`
measures `floats.Cosine(row, query)`.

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
  Dot, Cosine, Quadrance and Norm were refreshed separately with
  the same sample counts.
- Each scan visits distinct rows in a contiguous 64 MiB allocation.
  Pass `-scattered` to shuffle the row views before timing the scans.
  The rows repeat 64 Gaussian input patterns. Batch and cosine comparisons write
  scores. The Scan-prefixed cases accumulate a scalar or pair.
  Effective bandwidth counts encoded bytes once including scales.
  It excludes row headers, the cached query and output scores.
- Rates use decimal GB/s. Allocations are per operation, meaning one
  hot call or one complete scan. All reported medians were zero.

## Comparison with v0.3.2

We built both versions with the same `bench/search/main_test.go` and
alternated binaries on one logical CPU of an AMD EPYC 9V74, Linux amd64,
Go 1.27.5. Values are medians. The shared host showed substantial
variance. A dash indicates no significant difference at 5% in benchstat.
The timed calls below allocated zero bytes.

AVX-512, 16 samples per case, 240 ms for FP16 and 230 ms for Q4 and Q8.
Times are ns/vector for
`CosineBatch` on packed storage starting one byte past alignment.
The 16K scans construct borrowed views in groups of 256. They exclude
top-k selection.

| Format | Dimensions | Rows | v0.3.2 | Updated | Time change |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP16 | 100 | 256 | 42.6 | 21.7 | −49% |
| FP16 | 768 | 256 | 53.4 | 53.3 | — |
| FP16 | 784 | 256 | 125.0 | 63.6 | −49% |
| Q4 | 128 | 256 | 37.4 | 31.3 | −16% |
| Q4 | 768 | 256 | 153.2 | 139.0 | −9% |
| Q4 | 768 | 16K | 177.2 | 153.1 | −14% |
| Q4 | 3072 | 256 | 589.5 | 506.0 | −14% |
| Q8 | 768 | 256 | 146.6 | 141.8 | — |

For scattered storage, the prepared Q and FP16 kernels now request
the next row in L2. The hint aims to keep the widened query in L1. Adjacent
rows still rely on hardware prefetching. These AVX-512 scans used
64 MiB of randomly ordered, separately allocated, unaligned rows,
20 samples per case (270 ms for FP16, 240 ms for Q4 and Q8). Times include constructing borrowed
views and exclude result selection.

| Format | Dimensions | v0.3.2 ns/vector | Updated ns/vector | Time change |
| --- | ---: | ---: | ---: | ---: |
| FP16 | 100 | 343.2 | 135.1 | −61% |
| FP16 | 768 | 339.6 | 306.6 | — |
| FP16 | 784 | 692.4 | 290.2 | −58% |
| FP16 | 1536 | 606.6 | 407.8 | −33% |
| FP16 | 3072 | 1224.0 | 833.8 | −32% |
| Q4 | 384 | 210.4 | 207.1 | — |
| Q4 | 768 | 284.0 | 255.2 | −10% |
| Q4 | 1536 | 429.3 | 364.7 | −15% |
| Q4 | 3072 | 970.9 | 650.2 | −33% |
| Q8 | 384 | 217.4 | 214.2 | — |
| Q8 | 768 | 312.4 | 273.8 | −12% |
| Q8 | 1536 | 534.0 | 389.9 | −27% |
| Q8 | 3072 | 1086.5 | 813.4 | −25% |

Short, cache-resident rows showed mixed results. At 384 dimensions,
FP16 on 256 separate rows took 31.7 → 33.7 ns/vector (+6.5%) in a
28-pair check. The 20-pair comparison measured 31.6 → 32.0 ns/vector
without a significant difference. Packed batches of 256 at that length
were statistically unchanged.

With AVX-512 disabled on this CPU, the 3,072-dimensional scattered
scan took 19% less time for Q4 and 21% less for Q8 (18 samples, 250 ms).
At 768 dimensions neither AVX2 result changed significantly.

FP16 now uses masked loads for partial blocks. Q4 uses two registers
to look up signed codes directly in float64. The Q8 kernel still
squares the widened codes. Using two VNNI products to correct the
signed-byte bias showed no consistent benefit over 24 paired runs.
Batch and individual scoring returned identical top ten sets on the
GloVe, food review and Fashion-MNIST samples.

For 100-dimensional FP16, a separate 16-run comparison at 245 ms
per case measured 23.0 → 14.9 ns for encoding and 14.7 → 11.3 ns for
decoding. Individual cosine measurements at 784 dimensions varied
in both directions. The single-row kernel is unchanged.

Portable Go (`-tags noasm`), 20 samples per case, 768 dimensions.
The codec tests ran for 210 ms per sample and the sparse tests for 250 ms.
Encode cycles through 256 independently generated dense vectors.
Reusing the same input each call gave no significant change for Q4.
The sparse batch cases have 75% all-zero blocks at random positions.

| Portable operation | v0.3.2 | Updated | Time change |
| --- | ---: | ---: | ---: |
| FP16 Decode | 528 ns | 317 ns | −40% |
| Q4 Encode | 2,648 ns | 1,511 ns | −43% |
| Q4 Decode | 612 ns | 522 ns | −15% |
| Q8 Encode | 1,956 ns | 1,530 ns | −22% |
| Q8 Decode | 628 ns | 487 ns | −23% |
| Q4 sparse CosineBatch, 256 rows | 229 µs | 74 µs | −68% |
| Q8 sparse CosineBatch, 256 rows | 220 µs | 72 µs | −67% |

To reproduce, copy the current `bench/search/main_test.go` into the
v0.3.2 checkout to include the additional FP16 dimensions. In each
checkout run these commands from `bench` with a distinct output path.

```sh
go test -c -o /tmp/scan ./search
go test -tags noasm -c -o /tmp/portable ./search
```

Alternate the corresponding binaries from the two checkouts, append
each run to its respective file and compare with `benchstat old new`.

```sh
export GOMAXPROCS=1
/tmp/scan -test.run '^$' -test.benchmem -test.benchtime 245ms \
  -test.bench 'Scan/FP16/^(31|100|392|768|784|799|1536|3072)$/^(Encode|Decode|Cosine)$'
/tmp/scan -test.run '^$' -test.benchmem -test.benchtime 240ms \
  -test.bench 'Scan/FP16/^(31|100|128|384|768|784|1536|3072)$/^(Batch16|Batch256|Stream64MiB)$/packed'
/tmp/scan -test.run '^$' -test.benchmem -test.benchtime 270ms \
  -test.bench 'Scan/FP16/^(100|384|768|784|1536|3072)$/^(Stream64MiB|Batch256)$/separate'
/tmp/scan -test.run '^$' -test.benchmem -test.benchtime 230ms \
  -test.bench 'Scan/Q[48]/^(128|768|1536|3072)$/^(Stream64MiB|Batch256|Stream16K)$/packed'
/tmp/scan -test.run '^$' -test.benchmem -test.benchtime 240ms \
  -test.bench 'Scan/Q[48]/^(384|768|1536|3072)$/^(Stream64MiB|Batch256)$/separate'
/tmp/portable -test.run '^$' -test.benchmem -test.benchtime 210ms \
  -test.bench 'Q[48]Sparsity/Zero(0|75)/(Encode|CosineBatch)|Scan/^(Q4|Q8|FP16)$/^768$/^(Decode|Encode)$'
/tmp/portable -test.run '^$' -test.benchmem -test.benchtime 250ms \
  -test.bench 'Q[48]Sparsity/Zero(0|50|75|100)/CosineBatch'
```

## Comparison with v0.1.0

[Full measurements](scan.csv) compare tag `v0.1.0` (`9f7bf01`) with the
optimized build on AMD EPYC 9V74, Linux amd64, AVX-512 and Go 1.27.5.
The two builds alternated on one logical CPU. The full matrix used six
runs of 10 ms per case. The focused subset used ten runs of 45 ms for
single rows and 35 ms for batches. Values below are focused medians
in ns/vector. A dash means benchstat found no significant change at 5%.
The shared host had substantial variance, especially on large scans.

| 768 dimensions | v0.1.0 | Updated | Latency change |
| --- | ---: | ---: | ---: |
| FP16 Encode | 104.6 | 63.1 | −39.7% |
| FP16 Decode | 43.7 | 46.0 | — |
| FP16 Cosine | 120.6 | 99.3 | −17.7% |
| FP16 CosineBatch, 256 packed rows | 97.4 | 54.8 | −43.7% |
| FP16 streaming, 16,384 packed rows | 124.9 | 100.3 | −19.7% |
| Q8 Encode | 192.9 | 181.2 | — |
| Q8 Decode | 55.9 | 56.4 | — |
| Q8 Cosine | 216.3 | 209.8 | — |
| Q8 CosineBatch, 256 packed rows | 130.9 | 131.8 | — |
| Q8 streaming, 16,384 packed rows | 150.6 | 150.5 | — |
| Q4 streaming, 16,384 packed rows | 177.5 | 163.2 | −8.0% |

The streaming cases construct borrowed views in groups of 256 and score
them with CosineBatch. They exclude top-k selection, storage lookup and
allocation of backing bytes. The benchmark cycles through 256 seeded
Gaussian rows in distinct unaligned buffers. Packed rows are adjacent.
Separate rows are individually allocated and shuffled. The CSV reports
medians for each metric, counting only encoded row bytes for bandwidth.
All timed cases used zero heap allocations.

At 3,072 dimensions Q8 streaming fell from 752 to 678 ns/row and Q4
from 690 to 627. Preparing the widened query from 16 cosine rows helped
short Q8 batches at that dimension (638 to 545 ns/row). For 768-dimensional
separate rows the six-run 16K scan fell from 499 to 284 ns/row for FP16
and 476 to 224 for Q8. The latter includes prefetch changes already in
`71fbfdd`. Packed Q8 at 768 remains a bottleneck. Q8 still uses float64
reductions for the full-precision query. In trials against `71fbfdd`,
two independent Q8 accumulators increased hot 768-dimensional batch
latency from 124 to 183 ns/row. Prefetching every adjacent row also
slowed 4,096-dimensional sequential Q8 by 21% in a paired trial.

The [table implementation](https://github.com/kelindar/table/tree/3b74d9f/internal/simd/csrc)
combined FP16 conversion with magnitude validation and used one scale
per INT8 row. Q8 reads one half scale per 32 codes. FP16 here already
used F16C. Wider conversions and moving query checks outside the inner
batch loop saved time. Arm64 retains its native NEON half conversions.

On 24,576 scores per format across the six dimensions, maximum absolute
error against decoded float64 cosine was 3.37e-8 for FP16 and 1.36e-8
for Q8 or less in both builds. The [accuracy commands](../accuracy/README.md)
with `-compare` gave identical individual and batch top tens in each
build. Recall@10 was unchanged across builds.

| Dataset | Documents | Queries | FP16 | Q8 | Q4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| GloVe padded to 128 | 60,000 | 128 | 100% | 99.38% | 91.17% |
| OpenAI food reviews | 667 | 100 | 100% | 99.80% | 97.00% |
| Fashion-MNIST padded to 800 | 60,000 | 128 | 100% | 99.53% | 93.59% |

Run from the repository root with benchstat installed. Select an idle
logical CPU in place of CPU 2. For the focused run use ten iterations
and the filters `Scan/(FP16|Q8)/768/(Encode|Decode|Cosine)$` and
`Scan/(FP16|Q8|Q4)/(768|3072)/(Batch16|Batch256|Stream16K)$/packed`.

```sh
work=$(mktemp -d)
git archive 9f7bf01 | tar -x -C "$work"
cp bench/search/main_test.go "$work/bench/search/"
(cd "$work/bench" && go test -c -o "$work/tag" ./search)
(cd bench && go test -c -o "$work/new" ./search)
for i in 1 2 3 4 5 6; do
    for f in tag new; do
        GOMAXPROCS=1 taskset -c 2 "$work/$f" -test.run '^$' \
            -test.bench 'Scan/(FP16|Q8)/' -test.benchtime 10ms >>"$work/$f.log"
    done
done
benchstat -filter '.unit:ns/vector' "$work/tag.log" "$work/new.log"
```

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
| Quadrance | 337 | 3,135 | 309 | 1,956 |
| Dot32 | 301 | 2,855 | 266 | 2,851 |
| DotNorm | 330 | 3,475 | 333 | 3,558 |
| Cosine32 | 428 | 3,778 | 550 | 3,628 |
| ScanDot32 | 337 | 2,093 | 265 | 2,258 |
| DotBatch | 254 | 1,674 | 191 | 2,036 |

The 64 MiB DotBatch scans scored 3.94 million Q4 and 5.24 million Q8
rows/s. Both numbers include validation and writing one score per row.
AVX2 and AVX-512 widen the query once for DotBatch with at least 32 rows of up to 4,096
elements. Aligning the stack buffer to 64 bytes keeps each vector load
within one cache line. For other sizes AVX-512 Q4 shares query registers across
two rows and Q8 processes one row at a time.

### Large Q4 and Q8 cosine scans

Median thread CPU time in ns per row for `CosineBatch` on an EPYC 9V74
with AVX-512, Linux and Go 1.27.5. Each cell shows `9f7bf01` → optimized.
The 64 MiB scans visit the same borrowed rows in storage order or after
shuffling row descriptors. Neither implementation uses cached norms.

| Dimensions | Format | Hot, 128 rows | Sequential, 64 MiB | Shuffled, 64 MiB |
| ---: | --- | ---: | ---: | ---: |
| 768 | Q4 | 161 → 140 | 157 → 144 | 514 → 223 |
| 768 | Q8 | 128 → 121 | 134 → 127 | 559 → 262 |
| 1,536 | Q4 | 313 → 289 | 304 → 285 | 717 → 369 |
| 1,536 | Q8 | 251 → 231 | 273 → 244 | 831 → 473 |
| 3,072 | Q4 | 579 → 524 | 629 → 597 | 1,111 → 811 |
| 3,072 | Q8 | 494 → 445 | 646 → 612 | 1,250 → 880 |

Three paired runs alternated the two builds on one logical CPU using
kelindar/bench with 15 samples per run. Each scan used unaligned storage
and repeated 256 deterministic Gaussian rows. The paired check compared
every score before timing. All scores matched exactly and both builds
reported zero allocations. The shared host adds timing variability.

AVX2 and AVX-512 request the next nonadjacent row in L2 in 64-byte steps
when a prepared cosine query spans at least four blocks. AVX-512 also
unrolls four blocks at a time, keeping the original reduction order.
The gain depends on how often the next row is already in cache.
For a shuffled wall-clock comparison, run the standard SIMD command
above with `-scattered` and a separate CSV path.

### Extended query preparation and DotBatch prefetching

The next pass extended query preparation from 3,072 to 4,096 dimensions
and enabled the same scattered-row prefetch for DotBatch. Smaller queries
retain their previous stack buffers. Median thread CPU ns/row on the same
EPYC, comparing `3733517` → updated kernels over three paired runs with
nine samples each. All scores matched exactly with zero heap allocations.

| Operation | Dimensions | Format | Sequential, 64 MiB | Shuffled, 64 MiB |
| --- | ---: | --- | ---: | ---: |
| DotBatch | 1,536 | Q4 | 243 → 240 | 839 → 390 |
| DotBatch | 1,536 | Q8 | 210 → 215 | 945 → 525 |
| DotBatch | 3,072 | Q4 | 583 → 531 | 1,123 → 784 |
| DotBatch | 3,072 | Q8 | 633 → 635 | 1,145 → 823 |
| DotBatch | 4,096 | Q4 | 854 → 664 | 1,085 → 1,016 |
| DotBatch | 4,096 | Q8 | 903 → 850 | 1,652 → 1,165 |
| CosineBatch | 4,096 | Q4 | 1,107 → 944 | 1,646 → 1,129 |
| CosineBatch | 4,096 | Q8 | 1,069 → 997 | 1,770 → 1,254 |

### Short queries on amd64

For queries up to 512 dimensions the prepared path now reserves 4 KiB
instead of 24 KiB, plus 56 bytes for alignment. This saves clearing
20 KiB per batch. DotBatch prepares the query from 32 rows onward.
CosineBatch prepares from 16 rows after scoring the first row separately.

Median ns per row for 64 borrowed rows on one EPYC 9V74 logical CPU
with AVX-512 and Go 1.27.5. Each cell shows `cce47e9` → smaller buffer.
Five alternating runs per build used kelindar/bench with 19 samples of
5 ms and eight calls per group. All cases used zero heap allocations.

| Dimensions | Q4 DotBatch | Q4 CosineBatch | Q8 DotBatch | Q8 CosineBatch |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 12.8 → 9.1 | 18.4 → 13.5 | 12.5 → 7.8 | 17.1 → 13.9 |
| 128 | 26.6 → 22.3 | 39.6 → 35.6 | 23.5 → 19.3 | 34.4 → 30.7 |
| 384 | 62.9 → 57.5 | 86.5 → 82.9 | 52.7 → 48.1 | 76.4 → 72.6 |
| 512 | 78.9 → 74.4 | 108.4 → 104.0 | 68.0 → 60.3 | 99.9 → 91.8 |

The saving is per call and becomes small on long scans. For the full matrix, run
`go run ./search -batches -samples 19` from the bench module.

### Contiguous Q8 search at 768 dimensions

Prepared queries of 513–1,024 dimensions now use 8 KiB of stack space
plus alignment. A 768-dimensional query needs 6 KiB. The smaller frame
avoids clearing 16 KiB per call. Q4 and Q8 also validate each row against
a byte count computed once per batch.

Median ns per row on one EPYC 9V74 logical CPU, Go 1.27.5, Linux amd64.
Runs alternated between `8ca2be7` and the new batch path. Only the
16-row improvement was statistically significant. Trials with integer
norm reductions and extra loop unrolling did not justify changing the
scoring kernel.

| Q8 CosineBatch | Before | After | Runs per build |
| --- | ---: | ---: | ---: |
| 16 rows | 155.2 | 140.1 | 10 × 40 ms |
| 64 rows | 127.9 | 124.9 | 10 × 40 ms |
| 256 rows | 123.5 | 123.5 | 25 × 100 ms |
| 16,384 rows borrowed in groups of 256 | 141.7 | 139.3 | 25 × 100 ms |

### Encoding and storage

Median ns per 768-element vector on the same machine, with AVX-512.
The Encode comparison used 14 alternating runs of 90 ms per build
against the encoders in `8ca2be7`. Only FP4 and FP8 changed significantly
(benchstat, p < 0.001). The constructor columns use 12 runs of 40 ms
on the new build. Timings include the benchmark callback.

| Format | Encode before | Encode after | Borrow by length | Encode into buffer | Allocate and encode |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP4 | 233.7 | 151.4 | 7.7 | 153.1 | 280.2 |
| FP8 | 223.8 | 141.3 | 7.4 | 151.2 | 387.8 |
| FP16 | 59.5 | 65.1 | 7.4 | 59.7 | 494.5 |
| Q4 | 222.4 | 220.7 | 7.8 | 255.0 | 442.8 |
| Q8 | 179.6 | 182.1 | 8.8 | 204.4 | 490.7 |

All five formats measured zero heap allocations for reuse or borrowing
and one for newly allocated storage. Use `v.Encode(src)` to reuse a vector
or `NewQ8(src, buf)` to encode into a new view of existing bytes.

Run from the bench module. For older revisions, copy the benchmark
file into the baseline checkout before compiling the two test binaries.

```sh
GOMAXPROCS=1 go test ./search -run '^$' -bench 'Construction/.*/768/' -benchmem -benchtime 40ms
GOMAXPROCS=1 go test ./search -run '^$' -bench 'Scan/Q8/768/(Batch16|Batch64|Batch256|Stream16K)/packed' -benchtime 100ms
```

### Encoding vectors with partial SIMD groups

In v0.2.0, an extra group of eight could switch a whole vector to AVX2.
The encoder now keeps full groups on AVX-512 and handles only the
remainder with narrower instructions. At 784 dimensions this affects
FP4 alone, since 784 is divisible by 16 but not 32.

Median ns per vector, v0.2.0 → updated, across 18 alternating runs of
55 ms per case on one EPYC 9V74 logical CPU with Go 1.27.5 on Linux.
All cases reused storage and allocated zero bytes. The shared host had
high timing variance. The 768-dimensional control and FP8 and FP16 at
784 showed no significant change. Other differences had p ≤ 0.001
in benchstat.

| Dimensions | FP4 | FP8 | FP16 |
| ---: | ---: | ---: | ---: |
| 392 | 164.1 → 110.1 | 164.3 → 95.8 | 75.2 → 49.8 |
| 768 | 173.2 → 170.9 | 172.0 → 161.6 | 74.0 → 73.0 |
| 784 | 293.7 → 182.6 | 181.1 → 166.3 | 73.8 → 70.4 |
| 792 | 288.9 → 192.7 | 262.8 → 167.6 | 131.1 → 75.0 |

Use the same benchmark file in both builds. From the bench module, run
`GOMAXPROCS=1 go test ./search -run '^$' -bench 'Construction/FP.*/(392|768|784|792)/Encode$' -benchtime 55ms -benchmem`.

### Q4 and Q8 block sparsity

Each 768-dimensional vector has 24 blocks. The benchmark places the
specified number of all-zero blocks at independently shuffled positions
in each of 256 rows. Other blocks contain Gaussian values. Encoding
cycles through the inputs. CosineBatch scores all rows against a single
dense float32 query. The percentages count whole blocks, not individual
zero components.

Prepared AVX2 and AVX-512 cosine batches check the first and last
scale in each row. If either is zero, the loop skips zero-scale blocks.
Rows with nonzero endpoints use the dense loop even if interior blocks
are zero. The check requires no changes to the stored vectors.

Median µs per 256-row batch, v0.3.1 → updated, AMD EPYC 9V74,
Go 1.27.5 on Linux. Builds alternated on one logical CPU for eight
AVX-512 runs and six AVX2 runs of 55 ms per case. All cases allocated
zero bytes. At 50% and 75% zero blocks all reductions had p ≤ 0.002
in benchstat. Dense batches and dense 16,384-row scans showed no
statistically significant change.

| Zero blocks | Q4 AVX-512 | Q8 AVX-512 | Q4 AVX2 | Q8 AVX2 |
| ---: | ---: | ---: | ---: | ---: |
| 50% | 41.77 → 28.31 | 29.10 → 25.33 | 58.89 → 36.20 | 46.11 → 33.83 |
| 75% | 41.37 → 15.27 | 21.45 → 14.01 | 57.89 → 18.72 | 51.61 → 17.79 |

Use the same benchmark file for both builds. Run from `bench` and
set `GODEBUG=cpu.avx512f=off` to measure the AVX2 path.

```sh
GOMAXPROCS=1 go test ./search -run '^$' -bench 'Q.Sparsity/.*/CosineBatch|Scan/Q[48]/768/(Batch256|Stream16K)/packed' -benchtime 55ms -benchmem
```

#### Earlier Q8 measurements

Median times on an AMD EPYC 9V74 logical CPU, Go 1.27.5, Linux amd64.
Each cell shows v0.2.1 → updated. Builds alternated for 14 runs of
portable encoding and 16 runs of AVX-512 cosine, 45 ms per case.
All cases allocated zero bytes per operation. The shared host showed
substantial timing variability.

| Zero blocks | Portable Encode, µs/row | AVX-512 CosineBatch, µs/256 rows |
| ---: | ---: | ---: |
| 0% | 3.61 → 2.24 | 32.97 → 34.21 |
| 50% | 3.15 → 1.62 | 33.95 → 27.73 |
| 75% | 2.66 → 1.22 | 33.95 → 18.56 |
| 100% | 2.35 → 0.81 | 33.37 → 6.48 |

The portable encoder avoids tracking a signed peak and clears zero
blocks directly. The SIMD encoder is unchanged. For prepared AVX-512
cosine queries, a zero first scale selects a loop that skips zero-scale
blocks. Other rows retain the unrolled loop. Gains depend on block
placement. Zero-norm rows still return NaN.

In a separate dense comparison of 20 alternating runs of 60 ms,
sharing query loads across pairs reduced 8-row Q8 cosine latency from
1.448 to 1.282 µs (11.4%, p < 0.001). Neither the 256-row batch nor
the 16,384-row streaming scan showed a significant change.

Copy the updated benchmark file into both builds and run from `bench`.

```sh
GOMAXPROCS=1 go test -tags noasm ./search -run '^$' -bench 'Q8Sparsity/.*/Encode' -benchtime 45ms -benchmem
GOMAXPROCS=1 go test ./search -run '^$' -bench 'Q8Sparsity/.*/CosineBatch' -benchtime 45ms -benchmem
GOMAXPROCS=1 go test ./search -run '^$' -bench 'Scan/Q8/768/(Batch8|Batch256|Stream16K)/packed' -benchtime 60ms -benchmem
```

### Q4 and Q8 call overhead

The Q methods now reuse the validated block count and dispatch directly
to the selected assembly routine. DotBatch validates block lengths
without a generic method call per row. This helps most on short rows.

A paired Dot32 comparison against `2807705` on the same EPYC alternated
256-call groups in one process. Each entry is median thread CPU time
in ns per row over 87 samples. These timings are separate from the
elapsed-time CSVs above.

| Dimensions | Q4 before | Q4 after | Q8 before | Q8 after |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 34.5 | 21.0 | 33.0 | 19.8 |
| 128 | 52.1 | 40.3 | 50.1 | 36.7 |
| 384 | 94.2 | 83.3 | 86.1 | 75.3 |
| 768 | 161.4 | 150.6 | 144.1 | 138.6 |
| 1,536 | 305.6 | 293.1 | 262.5 | 251.0 |
| 3,072 | 564.0 | 551.6 | 519.8 | 502.3 |

In a separate 77-sample run, 64-row DotBatch at 32 dimensions took
7.1 ns/row for Q4 and 5.6 for Q8, down from 9.1 and 6.9 respectively.
At 1,536 dimensions, batch scores and Cosine32 showed no consistent
speedup. Small differences varied between runs on the shared host.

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
| DotNorm | 385 | 383 | 334 | 317 |
| Cosine | 369 | 306 | 305 | 278 |
| Cosine32 | 461 | 410 | 372 | 337 |
| Norm | 148 | 115 | 108 | 96 |
| Quadrance | 357 | 313 | 299 | 271 |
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

## Cosine scans without cached norms

The standard suite now includes four scoring-only scans. RowCosine
calls Cosine32. FusedCosine uses DotNorm and a precomputed query
inverse norm. CachedCosine times DotBatch and normalization, giving it
both inverse norms for free and counting four extra bytes read per row.
CosineBatch includes query normalization and reads only the stored rows.

The following paired check rotated all four methods and the pre-change
Cosine32 over the same unaligned 64 MiB of borrowed rows, 1,536 dimensions,
one pinned thread on the EPYC above. Entries are median thread CPU ns/row
over 41 SIMD or 9 portable samples. The baseline includes the earlier
dispatch changes. The host was shared, so elapsed times can vary widely.
Every method allocated zero bytes per scan after setup.

| Path | Before Cosine32 | RowCosine | FusedCosine | CachedCosine | CosineBatch | Batch p95 | M rows/s | GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4 AVX-512 | 475 | 465 | 407 | 240 | 327 | 434 | 3.06 | 2.64 |
| Q8 AVX-512 | 407 | 396 | 336 | 205 | 267 | 341 | 3.74 | 6.11 |
| Q4 portable | 2,526 | 2,607 | 2,634 | 2,542 | 2,844 | 4,808 | 0.35 | 0.30 |
| Q8 portable | 2,902 | 2,983 | 2,686 | 2,314 | 2,687 | 5,058 | 0.37 | 0.61 |

The SIMD batch took 36% more time for Q4 and 31% more for Q8 than
cached scoring. Portable Q4 showed no speedup. Single-row changes were
small in a separate 99-sample paired check at 1,536 dimensions. Hot
DotNorm went from 327 to 336 ns for Q4 and 311 to 306 ns for Q8.
Encode went from 432 to 430 and 342 to 342 ns, Decode from 94 to 94
and 73 to 70 ns. Dot32 and 64-row DotBatch stayed within 2%.

### Batch sizes and locality

```sh
GOMAXPROCS=1 go run ./search -batches -samples 5 -csv /tmp/contiguous.csv
GOMAXPROCS=1 go run ./search -batches -scattered -alternate -samples 3 -csv /tmp/scattered.csv
```

These runs use unaligned borrowed rows from one buffer or shuffled
separate allocations. The second alternates a query and its reversal.
The original matrix spanned 32 to 3,072 dimensions and 1 to 4,096 rows. Median
Cosine32 time divided by CosineBatch time over the 11 dimensions was
as follows. Short batches have less work to amortize validation.

| Rows | Q4 contiguous | Q8 contiguous | Q4 scattered | Q8 scattered |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1.00 | 0.96 | 0.99 | 1.00 |
| 4 | 1.15 | 1.03 | 1.13 | 1.15 |
| 64 | 1.42 | 1.50 | 1.47 | 1.46 |
| 1,024 | 1.55 | 1.58 | 1.79 | 1.79 |
| 4,096 | 1.47 | 1.49 | 1.37 | 1.55 |

### Kernel choices

The first row computes the query norm with the existing cosine reduction.
The remaining Q rows use one gocc call. AVX2 and AVX-512 can reuse a
bounded, aligned stack copy of the widened query. NEON reads the original
query directly. Each block contributes its signed scale times a dot
product and its squared scale times the code squares. AVX2 and NEON use
integer squares. AVX-512 now reuses widened lanes for both Q4 and Q8 squares. This handles signed byte −128 exactly.

On the EPYC, a hot 1,536-dimensional Q4 reduction measured 320 ns
with direct signed squares, 372 ns scaling before accumulation and
384 ns expanding unsigned squares. Trials with 1, 2, 4 and 8 concurrent
rows ranged from 268 to 285 ns for Q4 and 231 to 248 ns for Q8.
Extra streams and refined reciprocal square roots gave inconsistent
gains. The batch kernel keeps one sequential stream and uses hardware
square root. ARM64 was tested under emulation only.

## Scoring and selecting ten results

Prepare the [public data](../accuracy/README.md) first. These commands
include top-ten selection for the first held-out query over 11 samples.
Cached refers to DotBatch with precomputed reciprocal norms. The other
two columns need only the stored vector bytes.

```sh
GOMAXPROCS=1 go run ./accuracy -scan -input "$work/glove.f32" -dims 100 -queries 128
GOMAXPROCS=1 go run ./accuracy -scan -input "$work/food.f32" -dims 1536 -queries 100
GOMAXPROCS=1 go run ./accuracy -scan -input "$work/fashion.f32" -dims 784 -queries 128
```

| Dataset | Format | Cached | CosineBatch | Cosine32 |
| --- | --- | ---: | ---: | ---: |
| GloVe | Q4 | 1.6 ms | 1.8 ms | 3.9 ms |
| GloVe | Q8 | 1.6 ms | 2.1 ms | 3.6 ms |
| Food | Q4 | 157 µs | 202 µs | 289 µs |
| Food | Q8 | 141 µs | 188 µs | 261 µs |
| Fashion | Q4 | 6.5 ms | 11.1 ms | 12.5 ms |
| Fashion | Q8 | 6.6 ms | 8.6 ms | 12.2 ms |

## Q4 follow-up and generic scoring

A paired check against `56a92be` rotated the old and new functions over
identical, unaligned 64 MiB buffers at 1,536 dimensions. Each entry is
median thread CPU ns per row. The SIMD run used 99 samples and the
portable run used 15. Both included all score writes and excluded
top-ten selection. The cached comparison includes the normalization
loop. All calls allocated zero bytes.

| Path | Previous CosineBatch | New CosineBatch | Cached DotBatch |
| --- | ---: | ---: | ---: |
| Q4 AVX-512 | 297 | 293 | 221 |
| Q4 portable | 3,516 | 2,544 | 2,901 |
| Q8 portable | 3,045 | 2,015 | 2,771 |

This earlier Q4 kernel used two byte shuffles to look up exact squared
codes and summed unsigned bytes in groups of eight. It preserved the
float64 dot accumulation. One 25-sample run improved from 302 to 277 ns,
but the longer run above showed only a small gain. Some runs were flat.
That kernel spent about a third more time than cached scoring
on this CPU. The wide Q8 norm uses FMA. Portable Go computes
integer squares in a dedicated fused loop and retains the IEEE path
for infinite scales.

Generic methods add a small dispatch cost. In a separate 73-sample
hot comparison, Q4 dot with a 32-element float32 query took 17 ns
versus 13 ns with the previous method. At 1,536 elements it took 282
versus 280 ns.
The batch APIs dispatch independently of the public single-row methods.

## Compressed Q4 and Q8 pairs

The mixed Q4/Q8 kernel uses the same block reductions as Q4/Q4 and
Q8/Q8. It pairs low nibbles with the first 16 Q8 codes, high nibbles
with the next 16, and widens signed codes before multiplication where
needed to preserve −128. Dot skips both norm reductions. DotNorm and
cosine share a kernel. The float32 query and batch kernels are separate.

Hot medians in ns per 1,536-element pair on the same EPYC, 11 samples
of 128-call groups with kelindar/bench. The baseline is `5699776`.
Inputs are pre-encoded. All measurements had zero heap allocations.

| Operation | Before | After | Speedup |
| --- | ---: | ---: | ---: |
| Q4.Dot(Q8) | 12,300 | 151 | 81× |
| Q4.Cosine(Q8) | 12,900 | 310 | 42× |
| Q4.DotNorm(Q8) | 13,000 | 307 | 42× |
| Q8.DotNorm(Q4) | 12,500 | 303 | 41× |
| Q4.DotNorm(Q4) | 13,100 | 316 | 41× |
| Q8.DotNorm(Q8) | 11,200 | 271 | 41× |

The previous fallback called At on both operands for every component.
A separate 41-sample paired check found Q4/Q4 cosine unchanged at
336 ns. With SIMD disabled, Q4/Q8 cosine improved from 24.1 to 5.2 µs
in that check. Timings vary with host load.

Run the current pair cases from `bench` with the standard input generator.

```sh
GOMAXPROCS=1 go run . -bench Pair/ -size 1536 -n
GOMAXPROCS=1 go run -tags noasm . -bench Pair/ -size 1536 -n
```

## Compressed pairs with floating-point operands

For mixed pairs involving FP4, FP8 or FP16, one SIMD loop reads 32
elements from each input and accumulates the dot and both squared norms
in float64. Same-format FP DotNorm uses this loop too. Go handles the
tail. The reduction order can change the last bits. This path leaves
the float32 query, batch and Q-only kernels unchanged.

Hot times in ns per 1,536 elements on one AMD EPYC 9V74 logical CPU
with AVX-512, Go 1.27.5. Median of three runs per build, each with 15
samples of 5 ms. Both builds used the same benchmark source with
pre-encoded inputs and zero allocations per operation.

| Operation | 474eb1e | SIMD | Speedup |
| --- | ---: | ---: | ---: |
| FP4 × FP8 Dot | 11,600 | 624 | 18.6× |
| FP4 × FP8 Cosine | 12,100 | 635 | 19.1× |
| FP16 × Q4 Cosine | 15,700 | 584 | 26.9× |
| FP4 × FP4 DotNorm | 14,700 | 508 | 28.9× |
| FP8 × FP8 DotNorm | 9,800 | 727 | 13.5× |

From the bench module, run
`GOMAXPROCS=1 go run . -n -size 1536 -bench Pair/ -samples 15 -duration 5ms`.
Use `go run -tags noasm .` with the same flags for portable Go.
