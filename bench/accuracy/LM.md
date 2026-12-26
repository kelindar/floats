# Lloyd-Max accuracy and recall

On [32,768 Gaussian rows](lm_gaussian.csv), LMFP4 retained 83.09% of
the exact top-ten matches, versus 82.73% for NF4. That's nine additional
matches across 256 queries. LMFP8 retained 98.75%, versus 98.40% for
INT8. The small differences in these rankings may change with another
query sample.

## Results at 1,536 dimensions

All entries are percentages. Relative L2 is the reconstruction error.
Recall is overlap with exhaustive float32 cosine search, accumulated
in float64. The query stays in float32.

| Format | Relative L2 | Recall@1 | Recall@10 | Recall@100 |
| --- | ---: | ---: | ---: | ---: |
| FP16 | 0.021 | 100.00 | 100.00 | 99.96 |
| FP8 | 2.988 | 94.14 | 94.53 | 96.26 |
| MXFP8 | 2.645 | 94.92 | 94.96 | 96.59 |
| INT8 | 0.810 | 98.05 | 98.40 | 98.93 |
| LMFP8 | 0.639 | 99.22 | 98.75 | 99.17 |
| FP4 | 100.000 | 0.00 | 0.00 | 0.31 |
| MXFP4 | 11.264 | 71.09 | 81.84 | 86.22 |
| INT4 | 14.692 | 68.75 | 77.27 | 82.30 |
| NF4 | 10.583 | 75.39 | 82.73 | 87.18 |
| LMFP4 | 9.736 | 75.78 | 83.09 | 88.10 |

Raw FP4 rounded every normalized Gaussian row to zero. Its recall
reflects the deterministic ordering of ties.

The [real embedding test](lm_food.csv) held out 100 queries from 767
distinct OpenAI Cookbook food review vectors. LMFP4 had 10.533% relative
L2 and 96.4% Recall@10, versus NF4 at 11.337% and 96.0%. LMFP8 had
0.681% relative L2 and 99.5% Recall@10. INT8 had larger reconstruction
error (0.899%) but recovered three more top-ten matches (99.8%).

## Choice of scale and codebook

The [scale study](lm_study.csv) varies the policy independently of
the library kernels. The Gaussian codebook uses all 16 or 256 entries.
The scale is the larger of the RMS and the absolute peak divided by
5.5 (LMFP4) or 4.6 (LMFP8). This limits clipping on vectors with a few
large values. The [full comparison](lm_results.csv) includes all seven
library formats and three benchmark-only references.

The following table gives relative L2 percentages on the smaller
1,024-row tests at 1,536 dimensions. Each row uses 64 queries for recall.

| Format | Dataset | RMS | Guarded RMS | Two refinements | With exact zero |
| --- | --- | ---: | ---: | ---: | ---: |
| LMFP4 | Gaussian | 9.729 | 9.729 | 9.710 | 10.349 |
| LMFP4 | Sparse | 59.195 | 38.606 | 37.500 | 28.108 |
| LMFP4 | Heavy tails | 65.356 | 50.204 | 47.793 | 35.913 |
| LMFP4 | Outliers | 76.184 | 47.689 | 46.426 | 42.666 |
| LMFP8 | Gaussian | 0.640 | 0.639 | 0.637 | 0.641 |
| LMFP8 | Sparse | 37.049 | 2.368 | 2.341 | 0.993 |
| LMFP8 | Heavy tails | 52.696 | 2.485 | 2.459 | 2.165 |
| LMFP8 | Outliers | 63.365 | 2.422 | 2.361 | 2.427 |

**Sparse inputs need special care.** Both production codebooks model
dense Gaussian coordinates. A nonzero scale means that even zero maps
to a nonzero value. The experimental 15-level table with an exact zero
and a scale large enough to cover the peak reduced sparse relative L2
to 9.665% and increased Recall@10 from 64.53% to 87.03%. This alternative
lost precision on dense inputs. For sparse or heavy-tailed data, compare
the MX formats on your own queries before choosing LMFP4.

The [food review study](lm_food_study.csv) found that two scale refinements
lowered LMFP4 error to 10.478% with unchanged Recall@10. For LMFP8 they
lowered error to 0.678% and cost one top-ten match. A single least-squares
rescale changes the length of each vector but leaves its direction unchanged.

## Reproduction

Run from `bench`. See [input preparation and metrics](README.md#real-embeddings)
for the food review split and instructions for testing another embedding set.

```sh
go run ./accuracy -lm > accuracy/lm_results.csv
go run ./accuracy -lm -large > accuracy/lm_gaussian.csv
go run ./accuracy -study > accuracy/lm_study.csv
go run ./accuracy -lm -input /tmp/food.f32 -dims 1536 > accuracy/lm_food.csv
go run ./accuracy -study -input /tmp/food.f32 -dims 1536 > accuracy/lm_food_study.csv
GOMAXPROCS=1 go run ./accuracy -study -cost
```

The two sweeps use the same [datasets and seeds](README.md#method) at
384, 768, 1,536 and 3,072 dimensions. Both include maximum absolute
coordinate error, MSE, relative L2, reconstruction cosine loss, saturation,
underflow, zero rows, cosine score MAE and Recall@1, @10 and @100. CSV
rates are fractions. Saturation counts magnitudes beyond the largest
finite level times the selected scale.

- `-lm` calls the production Encode, Decode and Cosine32 methods for each
  library representation. Symmetric integers use the ranges ±7 and ±127
  with nearest-even rounding. NF4 uses the fixed 16-level NormalFloat table.
  All three use one absolute maximum per vector. Reference formats and
  scale studies score float32 reconstructions with float64 accumulation
  and round the final cosine score to float32.
- `-study` solves Gaussian centroids independently. `rms` uses unmodified
  RMS. `peak` maps the largest magnitude to the outermost centroid.
  `guard` uses the production thresholds. `guard-4.25` and `guard-6` vary
  the divisor. `ls1` and `ls2` start from guarded RMS and repeat quantization
  followed by the scale update `dot(input, codes) / dot(codes, codes)` once
  or twice, using the reconstruction values as codes. `zero` uses guarded RMS
  with 15 or 255 levels. `zero-peak` replaces the guard divisor with the
  outermost centroid on those tables.

The [scalar policy timings](lm_timings.txt) use kelindar/bench on Linux
amd64 with 31 samples of 6 ms and a rotating bank of 64 Gaussian rows.
They include float32 reconstruction and saturation accounting. All cases
used preallocated output and reported zero allocations. The paired test
measured 43% lower throughput for two LMFP4 refinements than for guarded
RMS. Timing variability left the LMFP8 difference inconclusive. Use the
[production benchmarks](../README.md) for packed SIMD encoding throughput.
