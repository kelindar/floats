# Reconstruction and retrieval

Run these commands from `bench`. The accuracy tool uses the five compressed vector
encoders and scores each stored row with `Cosine(query)`. The benchmark-only
references divide each row's absolute maximum by 127 (symmetric INT8,
nearest even), 448 (FP8) or 6 (FP4). They store one float32 multiplier
per row and score the reconstructed values. The library's FP formats
never scale automatically.

```sh
go run ./accuracy > accuracy/results.csv
go run ./accuracy -large > /tmp/large.csv
```

The [default sweep](results.csv) uses 1,024 documents and 64 separate
queries at each of 384, 768, 1,536 and 3,072 dimensions. It includes
normalized Gaussian and uniform rows, 95% sparsity, lognormally weighted
Gaussian values, occasional 40× outliers, varying block magnitudes and a
global scale sweep. The optional large run uses 32,768 Gaussian
documents and 256 queries at 1,536 dimensions. Seeds are 42 and 43.

- Reconstruction compares decoded rows with their inputs. Relative L2
  is the ratio of aggregate error norm to input norm. Cosine loss is the
  mean of one minus the cosine of each pair. Underflow counts nonzero
  values decoded as zero. Saturation counts inputs outside the stored
  range, including effects of FP16 scale rounding and Q4 asymmetry.
- Search compares every float32 query with every document. Ground truth
  accumulates the original float32 values in float64. Cosine MAE is the
  mean absolute score error. Recall@k averages the fraction of exact
  top-k IDs recovered per query. Ties prefer lower row IDs. A decoded
  zero row scores zero and contributes one to cosine loss.

## Public data

The command accepts little-endian, row-major float32 files. It holds
out the final `-queries` rows. Both documents and queries are zero-padded
to a multiple of 32 **for every format**. The CSV includes those zeros in
storage and reconstruction statistics. The downloads stay outside Git.

```sh
work=$(mktemp -d)
(
cd "$work" || exit 1
curl -fsSL https://github.com/piskvorky/gensim-data/releases/download/glove-wiki-gigaword-100/glove-wiki-gigaword-100.gz -o glove.gz
curl -fsSL https://raw.githubusercontent.com/openai/openai-cookbook/451420c3bdca32503c75d466e152e54a048f29a4/examples/data/fine_food_reviews_with_embeddings_1k.csv -o food.csv
for part in train t10k; do
    file=$part-images-idx3-ubyte.gz
    curl -fsSL "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/b2617bb6d3ffa2e429640350f613e3291e10b141/data/fashion/$file" -o "$file"
done
python3 - <<'PY'
import csv, gzip, json, struct
with open("glove.f32", "wb") as out, gzip.open("glove.gz") as f:
    assert f.readline().split() == [b"400000", b"100"]
    for _ in range(60128):
        out.write(struct.pack("<100f", *map(float, f.readline().split()[1:])))
with open("fashion.f32", "wb") as out:
    for part, count in [("train", 60000), ("t10k", 128)]:
        with gzip.open(part+"-images-idx3-ubyte.gz") as f:
            f.read(16)
            for _ in range(count):
                out.write(struct.pack("<784f", *f.read(784)))
with open("food.f32", "wb") as out, open("food.csv", encoding="utf-8") as f:
    seen = set()
    for row in csv.DictReader(f):
        buf = struct.pack("<1536f", *json.loads(row["embedding"]))
        if buf not in seen:
            out.write(buf)
            seen.add(buf)
PY
)
go run ./accuracy -input "$work/glove.f32" -dims 100 -queries 128 > accuracy/glove.csv
go run ./accuracy -input "$work/food.f32" -dims 1536 > accuracy/food.csv
go run ./accuracy -input "$work/fashion.f32" -dims 784 -queries 128 > accuracy/fashion.csv
```

[GloVe Wikipedia + Gigaword](glove.csv) uses the first 60,000 words
as documents and the next 128 as queries, padded to 128 dimensions.
[Fashion-MNIST](fashion.csv) uses the 60,000 training images and first
128 test images as raw pixel intensities, padded to 800 dimensions.
[OpenAI Cookbook food reviews](food.csv) keeps the first occurrence
of each distinct embedding, yielding 667 candidates and 100 queries.
These selections, padding and query counts affect recall.

## Measured Recall@10

| Format | GloVe | Food reviews | Fashion-MNIST |
| --- | ---: | ---: | ---: |
| FP16 | 100.00% | 100.00% | 100.00% |
| FP8 | 96.64% | 99.30% | 96.88% |
| FP4 | 74.92% | 0.90% | 16.88% |
| Q8 | 99.38% | 99.80% | 99.53% |
| Q4 | 91.17% | 97.00% | 93.59% |
| INT8 reference | 99.53% | 99.80% | 99.45% |
| Scaled FP8 reference | 97.50% | 99.10% | 95.94% |
| Scaled FP4 reference | 90.08% | 96.40% | 71.09% |

FP4 rounds every food review embedding to zero, leaving only ID-based
tie breaking. FP16 preserves the integer pixel values exactly. At 1,536
dimensions on the Gaussian sweep, Q4 and Q8 had relative L2 errors of
8.58% and 0.535%, with Recall@10 of 88.91% and 98.91%.

## Batch ranking parity

Run from `bench` with the same files as above. The comparison borrows
rows from unaligned storage, scores every query with both `Cosine(query)`
and `CosineBatch`, then compares the ordered top ten and Recall@10
against the original float32 data.

```sh
go run ./accuracy -compare -input "$work/glove.f32" -dims 100 -queries 128
go run ./accuracy -compare -input "$work/food.f32" -dims 1536 -queries 100
go run ./accuracy -compare -input "$work/fashion.f32" -dims 784 -queries 128
go run ./accuracy -compare
```

| Dataset | Rows × padded dimensions | Queries | Q4 Recall@10 | Q8 Recall@10 |
| --- | ---: | ---: | ---: | ---: |
| GloVe | 60,000 × 128 | 128 | 91.17% | 99.38% |
| Food reviews | 667 × 1,536 | 100 | 97.00% | 99.80% |
| Fashion-MNIST | 60,000 × 800 | 128 | 93.59% | 99.53% |
| Normalized Gaussian | 32,768 × 1,536 | 256 | 85.70% | 99.18% |

On the AVX-512 test host, both APIs produced identical Q4, Q8
and FP16 scores on these inputs. None of the three formats
changed a top-ten ordering. These results depend on the split,
deduplication and seeds above.

### Retrieval timing

From `bench`, point `FLOATS_DATA` at the directory containing the three
`.f32` files above. The benchmark skips these cases when the variable is unset.

```sh
FLOATS_DATA="$work" GOMAXPROCS=1 go test ./accuracy -run '^$' \
  -bench '^BenchmarkRetrieval$' -benchmem -benchtime 285ms -count 16
```

One operation scans the dataset, borrowing unaligned views in batches
of 256 and selecting the top ten. Each iteration advances to the next
held-out query. The packed case visits rows in storage order. The shuffled
case visits the same storage through a seeded permutation of row views.
Q4 and Q8 use the padded dimensions above. FP16 uses 100, 1,536 and
784 dimensions respectively. Encoding and shuffling are outside the timer.

Packed scan medians in milliseconds, including top-ten selection,
on Linux amd64, AMD EPYC 9V74 with AVX-512, Go 1.27.5. The two
binaries alternated on one logical CPU for 16 runs each. For comparison
copy the same benchmark test file into the v0.3.2 checkout. All timed
calls allocated zero bytes. A dash means benchstat found no significant
difference at 5%.

| Dataset | Format | v0.3.2 | Updated | Time change |
| --- | --- | ---: | ---: | ---: |
| GloVe | FP16 | 3.283 | 2.004 | −39% |
| GloVe | Q4 | 2.668 | 2.353 | −12% |
| GloVe | Q8 | 2.517 | 2.439 | — |
| Food reviews | FP16 | 0.079 | 0.077 | — |
| Food reviews | Q4 | 0.215 | 0.184 | −15% |
| Food reviews | Q8 | 0.187 | 0.187 | — |
| Fashion-MNIST | FP16 | 8.356 | 6.768 | −19% |
| Fashion-MNIST | Q4 | 9.638 | 8.673 | −10% |
| Fashion-MNIST | Q8 | 9.764 | 10.443 | — |

Storage order mattered for Q8. Shuffling Fashion-MNIST rows brought
the median from 17.75 to 15.46 ms with the updated prefetch hint.
Packed Q8 scans showed no reliable change on any of these datasets.
