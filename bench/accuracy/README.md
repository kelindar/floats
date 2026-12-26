# Quantization accuracy and recall

See [Lloyd-Max, integer and NF4 comparisons](LM.md) for the seven-format sweep,
scale experiments and real embedding results.

## MX accuracy

Run these commands from `bench`. Only the timing run depends on wall time.

```sh
go run ./accuracy > accuracy/results.csv
go run ./accuracy -large > accuracy/gaussian.csv
GOMAXPROCS=1 go run ./accuracy -cost
```

[The sweep](results.csv) tests 1,024 rows and 64 independent queries for
each dataset at 384, 768, 1,536 and 3,072 dimensions. The
[larger Gaussian run](gaussian.csv) uses 32,768 rows, 256 queries and
1,536 dimensions. These two runs use synthetic data. The optional real-data run is below.

## Results

In the larger Gaussian run, the threshold rule reduced the reconstruction
error for both formats. The recall changes were small with only 256 queries.
The table reports percentages, whereas CSV rates are fractions.

| Format and rule | Relative L2 | Recall@1 | Recall@10 | Recall@100 |
| --- | ---: | ---: | ---: | ---: |
| FP8 | 2.988 | 94.14 | 94.53 | 96.26 |
| MXFP8 floor | 3.121 | 93.36 | 94.45 | 96.14 |
| MXFP8 no-clip | 2.645 | 94.92 | 94.96 | 96.59 |
| MXFP8 threshold | 2.645 | 94.92 | 94.96 | 96.59 |
| MXFP4 floor | 11.797 | 71.09 | 81.68 | 85.70 |
| MXFP4 no-clip | 11.643 | 74.22 | 80.98 | 85.93 |
| MXFP4 controlled | 11.302 | 73.44 | 81.52 | 86.28 |
| MXFP4 threshold | 11.264 | 71.09 | 81.84 | 86.22 |
| MXFP4 minimum SSE | 11.256 | 73.05 | 81.91 | 86.19 |

Across the 28 smaller cases per format, threshold improved relative L2
in 26 cases and tied in two for each format. MXFP4 Recall@10 rose in 17,
tied in six and fell in five. MXFP8 Recall@10 rose in 20, tied in six and
fell in two. Both averaged about +0.8 percentage points with equal case
weights. Better reconstruction does not guarantee better rankings.

## Real embeddings

The [food review run](food.csv) uses OpenAI Cookbook's
[fine food review embeddings](https://github.com/openai/openai-cookbook/blob/main/examples/data/fine_food_reviews_with_embeddings_1k.csv).
Of 1,000 rows, 767 have distinct float32 byte strings. Keep the first
occurrence of each, then hold out the last 100 unique rows as queries
against the first 667. Without deduplication, 45 of the last 100 queries
would have exact matches in the candidate set.

| Format and rule | Relative L2 | Recall@1 | Recall@10 | Recall@100 |
| --- | ---: | ---: | ---: | ---: |
| FP8 | 3.000% | 98% | 99.3% | 99.34% |
| MXFP8 floor | 3.018% | 97% | 99.4% | 99.40% |
| MXFP8 threshold | 2.646% | 98% | 99.4% | 99.40% |
| MXFP4 floor | 11.656% | 89% | 96.6% | 97.62% |
| MXFP4 threshold | 11.254% | 93% | 96.2% | 97.76% |

MXFP4 improved relative L2 and Recall@1 but lost four of 1,000 possible
top-ten hits. Flat FP4 rounded every row to zero.

To reproduce from `bench`, download the CSV above to `/tmp/food.csv`.
The source file had SHA-256
`4722b4c7eeba136f050107ee9098d447fb67c4fbdcaa603f03651b268ce59ed6`.
The conversion uses only Python's standard library.

```sh
python3 - <<'PYTHON' > /tmp/food.f32
import csv, json, struct, sys
seen = set()
with open("/tmp/food.csv", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        data = struct.pack("<1536f", *json.loads(row["embedding"]))
        if data not in seen:
            sys.stdout.buffer.write(data)
            seen.add(data)
PYTHON
go run ./accuracy -input /tmp/food.f32 -dims 1536 -queries 100
```

For other cosine datasets, supply a headerless row-major little-endian
float32 file with nonzero finite rows. The command preserves input scales.
Use a positive multiple of 32 dimensions and leave at least 100 candidates
before the query rows. For predefined splits, concatenate candidates then
queries. The exact score matrix uses eight bytes per candidate-query pair.

## Method

Each synthetic row and query starts as a unit vector. The PCG seeds are (42, dimensions)
for rows and (43, dimensions) for queries. The generator starts from independent
standard normal coordinates and applies these changes before normalization.

- `gaussian` uses the original draws.
- `uniform` replaces them with values uniform on [−1, 1).
- `heavy` multiplies each coordinate by an independent lognormal draw with
  log standard deviation 1.5.
- `sparse` removes 95% of coordinates in expectation, keeping one designated
  coordinate per vector.
- `outliers` multiplies 1% of coordinates in expectation by 40.
- `blocks` cycles powers of two from 2⁻⁵ through 2⁵ across 32-value blocks.
- `global` applies a power of two from 2⁻⁸ through 2⁸ to each whole vector
  **after** normalization. It uses the same directions as `gaussian`.

The benchmark compares raw FP4/FP8 (`flat`) with independent scalar
implementations of MX scale selection. Every MX rule starts at the
`floor` exponent from revision `1477994`, the largest input exponent minus
2 or 8, bounded below by −127. The remaining rules adjust that exponent.

| Rule | Adjustment |
| --- | --- |
| no-clip | Raise by one when the scaled peak exceeds 6 or 448 |
| controlled | Raise above 7 or 464 |
| threshold | Raise above 7.25 or 464, except in the largest finite input exponent |
| rms | Raise when the scaled peak exceeds 6 or 448 and peak exceeds three times block RMS |
| sse | Minimize total squared error over the original exponent and its two neighbors |
| two | MXFP4 only, minimize squared error over the original exponent and one higher |

SSE ties favor the original exponent, then the higher one. All rules use
the package's scalar element rounding. Equal scale arrays reuse the previous
result because the encoded payload is then identical for fixed input.

**Reconstruction.** MSE and relative L2 aggregate over the full matrix.
Relative L2 divides the error's Euclidean norm by the input norm.
Cosine loss averages one minus the cosine between each row and its
reconstruction. Saturation counts inputs strictly outside the selected
finite range. Underflow counts nonzero inputs rounded to zero. Both divide
by all coordinates. `zero_rows` counts reconstructions with zero norm.

**Retrieval.** Ground truth uses exhaustive cosine search on uncompressed
float32 rows and queries with float64 accumulation. Each compressed score
uses the public `Cosine32` with the original float32 query. Cosine MAE
averages absolute score error across all pairs. Recall@k averages top-k set
overlap divided by k. Smaller row IDs win ties. A zero row gets a benchmark
score of zero and cosine loss of one. For example, all flat FP4 rows in
the larger Gaussian run collapse to zero, so their recall only reflects
the tie rule. SIMD reduction order can affect near ties.

**Cost.** [Scalar timings](timings.txt) use kelindar/bench with 11 samples
of 4 ms, rotating through 64 Gaussian rows and reusing output buffers.
The reference is the scalar floor simulation for each width and dimension.
At 1,536 dimensions on Linux amd64, threshold took 17.3 µs for MXFP4
and 11.1 µs for MXFP8. Three-candidate SSE took 53.5 µs and 36.1 µs
respectively. All reported zero allocations. These timings include rule
selection in the simulation. Use the [production benchmarks](../README.md)
to measure optimized encoding.

## Standard datasets

For a common vector-search baseline, use the angular split of
[ANN-Benchmarks](https://ann-benchmarks.com/) GloVe-100. Export the
`train` matrix followed by the `test` matrix as described above, appending
28 zeros to **each** row for the 32-value block size. Padding preserves
float32 cosine scores. Report the padded width for throughput and note
that the added zeros dilute per-coordinate MSE and saturation rates.
Use a fixed subset of queries for large datasets to bound memory usage.
The command recomputes exact cosine rankings for the supplied split.
For a modern text corpus, [Cohere Wikipedia](https://huggingface.co/datasets/Cohere/wikipedia-22-12-en-embeddings)
has 768-dimensional embeddings that fit MX blocks without padding.
