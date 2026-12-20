# Bonus - Embeddings, ANN index and hybrid search

Code: `vector/` (index, embedder, segment format) and `integration/vectors.py` (wiring into
`IntegratedDB`). Tests: `tests/vector/`, `tests/m6/test_semantic.py`. Benchmark:
`python -m benchmarks.bench_vector` -> `benchmark_results/vector/`.

## Model disclosure

| Field | Value |
|---|---|
| Model | `sentence-transformers/all-MiniLM-L6-v2` |
| Revision | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` (Hugging Face commit of the cached snapshot) |
| Dimension | 384, L2-normalised, cosine similarity = dot product |
| Source | Hugging Face Hub, loaded with `sentence-transformers` 6.3.0, run on CPU |
| Licence | Apache-2.0 |

The manifest (`model_id`, `revision`, `dimension`, `source`) is stored with the vector
metadata. Opening a database with a different model or dimension raises `ValueError`
instead of mixing incompatible vectors. Note: the benchmark files in
`benchmark_results/vector/` were produced before the revision lookup was fixed and show
`revision: unknown`. It is the same snapshot; a rerun of the benchmark records the hash.

Tests and `python -m integration.demo --quick` use `HashEmbedder` (a deterministic
bag-of-words hash, 256 dims) so they run offline in seconds. It is not a semantic model.

## Pipeline

1. `create_table(..., embed_column="description")` adds a `vec_segment` column as the table's last column.
2. Inside a transaction, inserted or changed texts are queued. At commit time they are
   embedded in one batch, written as one **segment** per table to the M2 `ObjectStore`
   (`VSG1` header, row ids + float32 matrix), and each row's `vec_segment` is set to the
   segment id in the same M4 transaction. So a row and its vector commit or roll back together.
3. After the commit succeeds, the in-memory IVF index is updated: deleted and changed rows are
   removed, new vectors added. An aborted transaction never touches the index.
4. Updating a row re-embeds only when the text column changed.

## Index

`vector.ivf.IVFIndex` is an inverted-file index in NumPy:

- k-means (10 iterations, seed 302) picks `nlist` centroids; every vector goes to the list of
  its nearest centroid.
- A search scores the query against the centroids, probes the `nprobe` closest lists and
  returns the exact top-k inside them (ties go to the smaller row id).
- The index retrains itself once it has grown to twice the size it was trained on.
- `vector.exact.exact_top_k` is the brute-force baseline used for ground truth.

## Hybrid search

`idb.semantic(table, text, k, filters=[(column, op, value), ...])` runs the structured
filter first (through the B+ tree when the filter allows it), then ranks only the matches:

- at most `max(10k, 200)` matches: exact ranking of those vectors;
- more: IVF search restricted to the matches, doubling `nprobe` until k hits are found or
  every list was probed.

## Persistence and crash behaviour

M4 rows (with their `vec_segment` ids) are the source of truth. The IVF index is derived data:

- `idb.save_vector_snapshot()` stores the trained index in the ObjectStore with a fingerprint
  of all `(row_id, segment)` pairs.
- On open, the snapshot is loaded only if the fingerprint matches the recovered rows;
  otherwise the index is rebuilt from the segments. If any vector changed after the snapshot
  (insert, delete or text update), the fingerprint no longer matches, so after a crash the
  index is rebuilt from what M4 recovered. `idb.vector_source[table]` reports `snapshot`, `rebuild` or `new`.
- The end-to-end demo checks that the same hybrid query returns the same answer before and
  after a simulated crash.

## Evaluation

Environment: Intel Core (family 6 model 158), 12 logical CPUs, Windows 11, Python 3.13.12,
seed 302. Data: synthetic warehouse product descriptions. Each point is 20 queries, 1 warm-up
and 5 timed runs, reported as the median per query. `nlist = max(16, sqrt(n))`.

Embedding: 50,000 descriptions in 208.8 s, so **239.5 texts/s** on CPU.

Recall@10 and latency per query (`vector_ann.csv`):

| Vectors | Exact ms | IVF nprobe=1 | IVF nprobe=4 | IVF nprobe=8 | Build ms |
|---|---|---|---|---|---|
| 1,000 | 0.11 | 0.91 @ 0.06 ms | 1.00 @ 0.13 ms | 1.00 @ 0.09 ms | 92 |
| 10,000 | 1.86 | 0.89 @ 0.06 ms | 0.995 @ 0.21 ms | 1.00 @ 0.60 ms | 280 |
| 50,000 | 12.96 | 0.97 @ 0.16 ms | 1.00 @ 0.91 ms | 1.00 @ 1.84 ms | 1,527 |

At k=50 recall needs a larger nprobe: at 50,000 vectors it is 0.81, 0.98 and 0.999 for
nprobe 1, 4 and 8. Index size is the raw vectors plus about 1% (77.5 MB against 76.8 MB at
50,000).

Hybrid search at 10,000 rows, price-range filter on a B+ tree index (`vector_hybrid.csv`):

| Selectivity | Matches | Path | Recall@10 | Median ms / query |
|---|---|---|---|---|
| 1% | 100 | exact | 1.00 | 8.6 |
| 10% | 1,000 | IVF + filter | 1.00 | 67.1 |
| 50% | 5,000 | IVF + filter | 1.00 | 294.7 |

The k=50, 50% row in the CSV (2,211 ms) did not reproduce: rerun alone it took 406-419 ms,
the same as k=10. It was most likely disturbed by another benchmark running at the same time.

## What the numbers say

- IVF pays off with size. At 50,000 vectors, nprobe=4 keeps recall@10 at 1.00 and is 14x
  faster than exact search. At 1,000 vectors exact search is already 0.1 ms, and probing
  every list (nprobe=32 with nlist=31) is slower than exact because of the extra copying.
- Hybrid latency is dominated by the structured part, not the vectors: the filter fetches
  every matching row through M4 (one page read per row). 5,000 matching rows cost about
  290 ms, and ranking them costs a few milliseconds.
- Recall is high even at nprobe=1 partly because the synthetic descriptions form tight
  clusters (8 categories). Real, more varied text would need a larger nprobe.

## Limitations

- Segments are never deleted: the M2 ObjectStore has no delete, so replaced vectors stay on disk.
- Retraining runs inside the post-commit lock, so the commit that triggers it waits for k-means.
- The filter path materialises matching rows to get their ids; an index-only id lookup would
  make the 50% case several times faster.
