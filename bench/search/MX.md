# MX performance

[Raw timings and quartiles](mx.csv) compare commit `1477994` with the new
encoder and kernels. The 192 comparisons cover 384, 768, 1536 and 3072
dimensions, with SIMD enabled and with `-tags noasm`. Both versions use
the same deterministic float32 inputs. Each encodes its own rows, so the
payload can differ when the scale changes.

## Results at 768 dimensions

Linux amd64, AMD EPYC 9V74 with 32 MiB L3, Go 1.27.5, one logical CPU.
Times are median ns per vector across 13 hot samples or five complete scans.
The last two columns give current throughput.
Each run reported zero median heap allocations per operation.

| Format | Case | Before | After | Speedup | M vectors/s | GB/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| MXFP4 | `Encode` | 375.0 | 259.0 | 1.45× | 3.86 | 13.44 |
| MXFP4 | `Decode` | 105.8 | 57.9 | 1.83× | 17.28 | 60.13 |
| MXFP4 | `ScanDot32` | 182.8 | 125.0 | 1.46× | 8.00 | 3.26 |
| MXFP4 | `ScanDotNorm32` | 193.3 | 156.3 | 1.24× | 6.40 | 2.61 |
| MXFP4 | `ScanCosine32` | 258.2 | 197.6 | 1.31× | 5.06 | 2.06 |
| MXFP8 | `Encode` | 522.2 | 268.5 | 1.94× | 3.72 | 14.39 |
| MXFP8 | `Decode` | 101.1 | 93.3 | 1.08× | 10.72 | 41.40 |
| MXFP8 | `ScanDot32` | 280.5 | 196.9 | 1.42× | 5.08 | 4.02 |
| MXFP8 | `ScanDotNorm32` | 227.3 | 220.8 | 1.03× | 4.53 | 3.59 |
| MXFP8 | `ScanCosine32` | 306.1 | 269.5 | 1.14× | 3.71 | 2.94 |

The two builds ran separately on a shared host. Speedup is the ratio
of the two medians. The nearest-rank 25th and 75th percentiles in the CSV
describe timing variability within each run. Use the paired results below
when drawing conclusions about the hot kernels.

## Cross-check

To separate host load from kernel performance, a second test linked the
archived Go and assembly sources under a private import path in a temporary
copy of the benchmark module. Each version encoded its own inputs from the
same seeded stream as the hot cases. `kelindar/bench` alternated each pair
of callbacks for 35 samples of at least 4 ms each with 128 calls per group.
The paired comparisons below use its 95% bootstrap verdicts at 768 elements.

The table shows changes in throughput. A dash means that the paired test
did not establish a difference. Go denotes the portable build.

| Operation | SIMD MXFP4 | SIMD MXFP8 | Go MXFP4 | Go MXFP8 |
| --- | ---: | ---: | ---: | ---: |
| `Encode` | +60% | — | — | -15% |
| `Decode` | +46% | — | — | 2.8× |
| `Norm` | — | — | — | — |
| `Dot` | — | — | — | — |
| `Dot32` | — | — | — | — |
| `DotNorm32` | — | — | — | — |
| `Cosine32` | — | — | — | — |
| `Cosine` | — | — | — | — |
| `DistanceSquared` | — | +15% | 9.1× | — |

## Workload

- Hot cases use one pair of dense Gaussian rows and a float32 query.
  Each sample runs groups of 128 operations for at least 4 ms. Bandwidth
  counts the logical input and output bytes, including the float32 side
  for conversions and mixed-precision products.
- Scan cases stream distinct slices of at least 64 MiB of encoded rows per
  pass. The contents repeat 64 random patterns. Each operation scores all
  rows against a single float32 query and sums the results. Allocation
  counts are per pass. Effective GB/s counts payload and scale bytes once,
  excluding slice headers, the cached query and repeated reads.
- A scan exceeding L3 can still be compute-bound. On the original build,
  a CPU profile of 2.5 million alternating 768-dimensional MXFP4/MXFP8
  encode pairs attributed 2.41 of 2.50 sampled seconds to `mxQuantizeSIMD`.
  That amd64 kernel reduced absolute peaks and reloaded input values to
  apply the scale before rounding and packing. A separate profile with
  equal call counts for Decode, Dot, Dot32, DotNorm32, Cosine, Cosine32,
  Norm and DistanceSquared attributed 21% of samples to the distance kernel.

## Reproduction

Run from the repository root. Set the CPU to an available logical core and
raise `-mib` above its last-level cache size. Use the regular search adapter
for both revisions. The historical `baseline` build tag emulates methods
missing from an older revision and is unnecessary here.

```sh
tmp=$(mktemp -d)
mkdir "$tmp/before"
git archive 1477994 | tar -x -C "$tmp/before"
cp bench/search/*.go "$tmp/before/bench/search/"
for revision in before after; do
    root=$PWD
    if [ "$revision" = before ]; then root="$tmp/before"; fi
    for mode in simd portable; do
        tags='prelm'
        if [ "$mode" = portable ]; then tags=prelm,noasm; fi
        (cd "$root/bench" && go build -buildvcs=false -tags "$tags" -o "$tmp/run" ./search)
        GOMAXPROCS=1 taskset -c 2 "$tmp/run" -mx -mib 64 -samples 13 -scans 5 \
            -csv "$tmp/$revision-$mode.csv"
    done
done
```

## Additional checks

Independent paired tests on 3,072 Gaussian coordinates measured 959 ns
for MXFP4 encoding (+51% throughput) and 904 ns for MXFP8 (+58%).
MXFP4 decoding improved by 45% and MXFP8 squared distance by 24%.
Two further portable Go encoding tests at 768 and 1,536 dimensions
did not reproduce the significant MXFP8 slowdown in the first paired run.
Treat portable encoding speed as uncertain.

For MXFP4, a local AVX-512 experiment reused the peak and unpacked
registers to compare squared errors at two scales only when the scaled
peak exceeded 7. It took 658 ns per 1,536-element Gaussian row versus
445 ns for the threshold rule (median of 21 alternating samples per
variant, 20,000 encodes each). The trial used finite, normal-range
inputs. The small reconstruction gain did not justify keeping the extra
kernel. The [scalar comparison](../accuracy/README.md) retains both rules.

The MXFP4 mixed kernels now extract nibbles directly into lookup indices
on AVX-512. NEON constructs exact float64 half-unit values from two table
lookups. Both paths still accumulate in float64 and apply scales per
block. ARM64 correctness was tested under QEMU. These timings are amd64 only.
The MXFP8 mixed kernel is unchanged, so the separate-run scan differences
for MXFP8 cannot be attributed to faster scoring code.

A separate 45-sample paired scan used the same 64 MiB of encoded MXFP4
storage for both revisions, with one Gaussian pattern repeated across rows.
At 1,536 dimensions, Dot32 took 364.6 ns per row (2.74 million vectors/s,
2.24 GB/s), a 14% throughput gain. The gain was 17% at 3,072 dimensions.
The 768-dimensional result and the 1,536-dimensional DotNorm32 result
were inconclusive. This test isolates scoring from the encoding policy.
