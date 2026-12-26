# Lloyd-Max throughput

The original [SIMD results](lm-simd.csv) and [portable results](lm-noasm.csv)
compare all seven representations on the same seeded inputs. See
[accuracy and recall](../accuracy/LM.md) for a separate comparison with
integer and NF4 references.

Linux amd64, AMD EPYC 9V74 with AVX-512, Go 1.27.5. One logical CPU
per process on a shared host. Times are medians. The CSVs include
quartiles, effective decimal GB/s, vectors/s and allocations. The two
builds ran separately with different sample counts. Host contention
affected timings, especially the portable run. Small differences between
formats or runs are inconclusive. All LM cases reported zero median
allocations per operation.

## Encoding, decoding and compressed search

These paired results use commit `69281f8` as the baseline. Both builds
used the same Gaussian inputs and preallocated buffers on the EPYC 9V74.
The hot measurements are median thread CPU times over 39 samples with
256 calls per batch, using kelindar/bench on one logical CPU. Each
operation measured zero allocations. Times are nanoseconds per row.

| 1,536 dimensions | Before | After | Speedup |
| --- | ---: | ---: | ---: |
| AVX-512 LMFP4 Encode | 752.1 | 627.4 | 1.20× |
| AVX-512 LMFP4 Decode | 127.4 | 101.1 | 1.26× |
| AVX-512 LMFP8 Encode | 1502.9 | 960.9 | 1.56× |
| AVX-512 LMFP8 Decode | 289.1 | 142.6 | 2.03× |
| AVX-512 LMFP8 Dot | 539.9 | 243.2 | 2.22× |
| AVX-512 LMFP8 Cosine | 944.7 | 579.1 | 1.63× |
| AVX-512 LMFP8 Norm | 454.2 | 293.5 | 1.55× |
| AVX-512 LMFP8 DistanceSquared | 910.1 | 544.7 | 1.67× |
| AVX-512 MXFP8 Decode | 195.0 | 174.9 | 1.12× |
| Portable LMFP4 Encode | 14183.2 | 9275.5 | 1.53× |
| Portable LMFP4 Decode | 3623.3 | 1729.0 | 2.10× |
| Portable LMFP4 DotNorm32 | 8489.1 | 2763.7 | 3.07× |
| Portable LMFP4 Cosine32 | 5822.6 | 2088.8 | 2.79× |
| Portable LMFP8 Encode | 13846.5 | 8433.8 | 1.64× |
| Portable LMFP8 Decode | 3367.0 | 1870.5 | 1.80× |
| Portable LMFP8 DotNorm32 | 7486.4 | 2590.2 | 2.89× |
| Portable LMFP8 Cosine32 | 7223.7 | 2814.0 | 2.57× |

A separate 64 MiB sequential scan used the same LMFP8 bytes in both
builds and one compressed query. Median wall times across 41 samples
fell from 640 to 286 ns/row for Dot (3.50 M rows/s, 5.39 GB/s) and
from 1,037 to 626 ns/row for Cosine (1.60 M rows/s, 2.46 GB/s).
These are descriptive medians on a shared host. The benchmark's
confidence checks were inconclusive.

The baseline already used VBMI for float32 queries. Hot LMFP8 Dot32
and Cosine32 were 13% and 9% lower in throughput in the first run,
then within 1% of baseline in a 71-sample repeat on another logical
CPU. Scan DotNorm32 took 466 vs 470 ns/row. There was no clear
improvement for native mixed search. MXFP8 now expands a complete
32-value block together. Repeat decode speedups ranged from 1.07×
to 1.13× at 384, 768, 1,536 and 3,072 dimensions.

## LMFP8 mixed search with AVX-512 VBMI

For an LMFP8 row, the optimized path looks up 64 indices at once. It uses
four 128-byte tables containing the four bytes of each negative centroid.
The other half of the codebook differs by reflection and a sign bit.
Reassembling the bytes in query order preserves the original float32
Dot32 and float64 cosine reduction order. The extra 512 bytes are shared
across all rows. No stored indices or scale bytes change.

The following paired medians supersede the original mixed LMFP8 timings
below on CPUs with VBMI. They compare the previous AVX-512 lookup with
the byte lookup on the same AMD EPYC 9V74, one logical CPU, Go 1.27.5.
Every operation reported zero allocations.

| 1,536 dimensions | Previous ns/row | VBMI ns/row | Speedup | M rows/s |
| --- | ---: | ---: | ---: | ---: |
| Hot Dot32 | 321.5 | 180.0 | 1.79× | 5.56 |
| Hot DotNorm32 | 588.8 | 394.7 | 1.49× | 2.53 |
| Hot Cosine32 | 659.6 | 463.5 | 1.42× | 2.16 |
| Scan Dot32 | 380.9 | 248.5 | 1.53× | 4.02 |
| Scan DotNorm32 | 647.2 | 438.1 | 1.48× | 2.28 |
| Scan Cosine32 | 764.0 | 537.1 | 1.42× | 1.86 |

The paired test used kelindar/bench with 41 alternating samples of at
least 4 ms each. Both revisions borrowed the same bytes. Scans used
64 MiB of distinct Gaussian rows. Hot Dot32 speedups at 384, 768 and
3,072 dimensions were 1.49×, 1.62× and 2.01×. The cosine difference at
384 and 768 dimensions was inconclusive. The runs used a shared host.
In 10,000 differential trials, all four float32 outputs per query matched
bit for bit, including odd lengths, arbitrary indices and extreme queries.

### How close is it to INT8?

The [kernel comparison](testdata/lm8.c) uses the same eight hot 1,536-byte
rows and float32 query, interpreting the bytes as signed integers or LM
indices. It times the dot and cosine reductions with matching accumulator
precision. It excludes Go dispatch, scale multiplication and the final
cosine division. These are throughput measurements, not a comparison of
the resulting scores. The [accuracy study](../accuracy/LM.md) quantizes
the same source vectors for each format.

| Median ns per row, 41 interleaved samples | Signed INT8 | LMFP8 AVX-512 | LMFP8 VBMI | VBMI throughput vs INT8 |
| --- | ---: | ---: | ---: | ---: |
| Dot32 | 82.6 | 271.0 | 120.8 | 68% |
| Cosine32 | 301.2 | 608.2 | 383.8 | 78% |

The remaining difference is mainly the byte permutations and interleaves
required to reconstruct exact float32 levels. To repeat on Linux amd64
with VBMI, run from the repository root and select an available CPU.

```sh
clang-19 -O3 -fno-fast-math -mavx512f -mavx512bw -mavx512vnni -mavx512vbmi \
  -mfma -mprefer-vector-width=512 bench/search/testdata/lm8.c -o /tmp/lm8
sed -n '/^var lmBook8 =/,/^}/p' lm_tables.go | sed '1d;$d;s/,/ /g' | taskset -c 1 /tmp/lm8
```

To compare the two public API paths, run the SIMD benchmark at the end of
this page twice, once with `GODEBUG=cpu.avx512vbmi=off` and once with
normal CPU detection. Save each run to a separate CSV.

## Original hot inputs, 1,536 dimensions

Nanoseconds per vector. Hot measurements use groups of 128 calls to
amortize the timer. Encode includes the RMS and peak pass.

| Operation | LMFP4 SIMD | LMFP4 Go | LMFP8 SIMD | LMFP8 Go |
| --- | ---: | ---: | ---: | ---: |
| Encode | 717.7 | 12,199.1 | 1,589.3 | 13,763.6 |
| Decode | 125.7 | 3,330.4 | 336.3 | 6,371.6 |
| Dot | 209.4 | 8,914.1 | 620.3 | 9,849.5 |
| Dot32 | 139.9 | 3,691.5 | 349.7 | 2,214.9 |
| DotNorm32 | 391.3 | 9,313.7 | 581.8 | 14,348.2 |
| Cosine | 538.1 | 11,518.2 | 928.2 | 14,611.1 |
| Cosine32 | 431.7 | 8,267.6 | 632.6 | 12,206.6 |
| Norm | 266.1 | 3,126.4 | 493.3 | 2,969.2 |
| DistanceSquared | 556.9 | 10,136.4 | 923.2 | 29,703.0 |

## Original sequential scans, 1,536 dimensions

Each scan visits at least 64 MiB of distinct encoded storage, exceeding
the 32 MiB last-level cache. The rows repeat 64 Gaussian input patterns.
Each LM row has its own scale. The query stays in float32. Bandwidth
counts the payload and metadata once per row, excluding the cached
query and slice headers. DotBatch writes all scores. The other scans
accumulate scores. Allocation counts are per complete scan.

| Format | SIMD Dot32 ns | M vectors/s | GB/s | DotBatch ns/row | Cosine32 ns |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP16 | 228.4 | 4.38 | 13.45 | 417.5 | 493.7 |
| FP8 | 183.6 | 5.45 | 8.37 | 347.9 | 281.9 |
| MXFP8 | 410.4 | 2.44 | 3.86 | 461.5 | 621.5 |
| LMFP8 | 341.8 | 2.93 | 4.51 | 358.8 | 734.5 |
| FP4 | 125.2 | 7.99 | 6.13 | 237.7 | 222.4 |
| MXFP4 | 429.2 | 2.33 | 1.90 | 591.0 | 512.5 |
| LMFP4 | 183.8 | 5.44 | 4.20 | 130.7 | 419.5 |

LM DotBatch validates the rows and calls the SIMD Dot32 kernel per row.
Its timings can differ from the accumulation loop even with the same kernel.
The LMFP4 Dot32 scan varied from 150 to 207 ns between quartiles.
The fused cosine and squared-norm kernels widen to float64 for accuracy.
For ranking by cosine with known norms, use Dot32 and cached inverse norms.

## Original kernel experiments

In a separate AVX-512 C experiment at 1,536 dimensions, 37 interleaved
samples of 10,000 dot products over eight hot rows gave these median
times. These measurements exclude Go calls and per-row scale updates.
They isolate lookup cost and do not predict scan time directly.

| Reconstruction used for Dot32 | ns per row |
| --- | ---: |
| Signed INT8 conversion | 56.9 |
| LMFP4 single-register lookup | 84.2 |
| LMFP8 direct gather | 595.0 |
| LMFP8 full segmented lookup | 452.8 |
| LMFP8 symmetric segmented lookup | 277.3 |
| Piecewise linear approximation | 147.9 |

Folding the LMFP8 table by sign improved throughput 2.15× over gathers.
Exact LMFP8 still took 4.87× the time of signed INT8 conversion.
Interpolation changed scores. The shipped kernels use exact reconstruction
on all platforms. ARM64 was tested under QEMU without native timings.

## Reproduction

Run from the repository root. Pick an available CPU and set the dataset
size above its last-level cache. The SIMD run used 13 hot samples and
five scans, the portable run nine and three. Increase both counts for
more stable estimates.

```sh
cd bench
go build -o /tmp/lm-simd ./search
go build -tags noasm -o /tmp/lm-portable ./search
GOMAXPROCS=1 taskset -c 2 /tmp/lm-simd -lm -samples 13 -scans 5 -mib 64 -csv /tmp/lm-simd.csv
GOMAXPROCS=1 taskset -c 3 /tmp/lm-portable -lm -samples 9 -scans 3 -mib 64 -csv /tmp/lm-noasm.csv
```
