"""Bonus evaluation: IVF vs exact top-k, and hybrid search through IntegratedDB.

Run: python -m benchmarks.bench_vector            (MiniLM, 1k/10k/50k vectors, 5 runs)
     python -m benchmarks.bench_vector --quick    (hash embeddings, small sizes, 2 runs)
Embedding time is measured separately from index build and search time.
"""

import argparse
import json
import random
import time
import tracemalloc
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks.charts import bar_chart
from benchmarks.protocol import environment, summary, timed, write_csv
from integration import domain
from integration.integrated_db import IntegratedDB
from vector.exact import exact_top_k
from vector.ivf import IVFIndex


class CachedEmbedder:
    """Serve precomputed vectors so IntegratedDB loads do not re-embed (embedding is timed separately)."""

    def __init__(self, inner, texts, vectors):
        self.inner, self.manifest = inner, inner.manifest
        self.cache = dict(zip(texts, vectors))

    def embed(self, texts):
        missing = [t for t in texts if t not in self.cache]
        if missing:
            self.cache.update(zip(missing, self.inner.embed(missing)))
        return np.stack([self.cache[t] for t in texts])


def _queries(count: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    out = []
    for _ in range(count):
        nouns, adjectives, purpose = domain.VOCAB[rng.choice(sorted(domain.VOCAB))]
        out.append(f"{rng.choice(adjectives)} {rng.choice(nouns)} {purpose}")
    return out


def _recall(truth, found) -> float:
    return len({i for i, _ in truth} & {i for i, _ in found}) / max(1, len(truth))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--runs", type=int)
    parser.add_argument("--seed", type=int, default=302)
    parser.add_argument("--output", type=Path, default=Path("benchmark_results/vector"))
    args = parser.parse_args()
    if args.quick:
        from vector.embed import HashEmbedder
        embedder, counts, ks, nprobes, selectivities, hybrid_n = HashEmbedder(), [1000, 3000], [10], [1, 8], [0.1], 1000
    else:
        from vector.embed import MiniLMEmbedder
        embedder, counts, ks, nprobes = MiniLMEmbedder(), [1000, 10000, 50000], [1, 10, 50], [1, 4, 8, 16, 32]
        selectivities, hybrid_n = [0.01, 0.1, 0.5], 10000
    runs = args.runs or (2 if args.quick else 5)
    out = args.output
    data = domain.generate(max(counts), args.seed)
    texts = [row[3] for row in data["product"]]
    query_texts = _queries(20, args.seed)

    started = time.perf_counter()
    vectors = embedder.embed(texts)
    embed_s = time.perf_counter() - started
    queries = embedder.embed(query_texts)
    embedding = [{"model_id": embedder.manifest["model_id"], "revision": embedder.manifest["revision"],
                  "dimension": embedder.manifest["dimension"], "texts": len(texts),
                  "seconds": round(embed_s, 3), "texts_per_s": round(len(texts) / embed_s, 1)}]

    ann_rows, raw = [], []
    for n in counts:
        ids, matrix = np.arange(1, n + 1), vectors[:n]
        tracemalloc.start()
        started = time.perf_counter()
        index = IVFIndex(matrix.shape[1], nlist=max(16, int(np.sqrt(n))), nprobe=8, seed=args.seed)
        index.train(matrix)
        index.add(ids, matrix)
        build_ms = (time.perf_counter() - started) * 1000
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        for k in ks:
            truth = [exact_top_k(matrix, ids, q, k) for q in queries]
            _, exact_times = timed(lambda: [exact_top_k(matrix, ids, q, k) for q in queries], runs)
            per_query = [t / len(queries) for t in exact_times]
            ann_rows.append({"vectors": n, "k": k, "method": "exact", "nprobe": "", "recall": 1.0,
                             "build_ms": 0.0, "index_bytes": matrix.nbytes, "peak_mem_bytes": matrix.nbytes,
                             **summary(per_query)})
            for nprobe in nprobes:
                found, times = timed(lambda: [index.search(q, k, nprobe=nprobe) for q in queries], runs)
                per_query = [t / len(queries) for t in times]
                raw += [{"vectors": n, "k": k, "nprobe": nprobe, "run": i + 1, "ms_per_query": t}
                        for i, t in enumerate(per_query)]
                ann_rows.append({"vectors": n, "k": k, "method": "ivf", "nprobe": nprobe,
                                 "recall": float(np.mean([_recall(t, f) for t, f in zip(truth, found)])),
                                 "build_ms": round(build_ms, 1), "index_bytes": index.nbytes(),
                                 "peak_mem_bytes": peak, **summary(per_query)})
            print(f"n={n} k={k} done")

    # Hybrid search through the integrated database: price filter (indexed) + semantic ranking.
    hybrid_rows = []
    cached = CachedEmbedder(embedder, texts + query_texts, list(vectors) + list(queries))
    with TemporaryDirectory() as temp:
        with IntegratedDB(Path(temp) / "db", embedder=cached) as idb:
            idb.create_table("product", domain.SCHEMA["product"], index_on=("price",), embed_column="description")
            started = time.perf_counter()
            rows = data["product"][:hybrid_n]
            domain.insert_rows(idb, "product", rows)
            load_s = time.perf_counter() - started
            prices = sorted(row[4] for row in rows)
            index = idb.vectors.indexes["product"]
            for selectivity in selectivities:
                cutoff = prices[max(0, int(selectivity * len(prices)) - 1)]
                filters = [("price", ">=", 0.0), ("price", "<=", cutoff)]
                allowed = idb.filtered_ids("product", filters)
                for k in ks:
                    hybrid, times = timed(lambda: [idb.semantic("product", t, k, filters) for t in query_texts], runs)
                    ids_matrix = index.get_vectors(sorted(allowed))
                    truth = [exact_top_k(ids_matrix[1], ids_matrix[0], q, k) for q in queries]
                    found = [[(row[0], s) for row, s in hits] for hits in hybrid]
                    hybrid_rows.append({"rows": len(rows), "selectivity": selectivity, "matching": len(allowed),
                                        "k": k, "recall": float(np.mean([_recall(t, f) for t, f in zip(truth, found)])),
                                        "load_s": round(load_s, 2), "vector_source": idb.vector_source["product"],
                                        **summary([t / len(query_texts) for t in times])})

    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "vector_ann.csv", ann_rows)
    write_csv(out / "vector_raw.csv", raw)
    write_csv(out / "vector_hybrid.csv", hybrid_rows)
    write_csv(out / "vector_embedding.csv", embedding)
    (out / "vector_environment.json").write_text(json.dumps(
        {**environment(args.seed, f"warehouse product descriptions, {max(counts)} rows"),
         "model": embedder.manifest}, indent=2))
    largest, k_mid = max(counts), ks[len(ks) // 2]
    pick = [r for r in ann_rows if r["vectors"] == largest and r["k"] == k_mid]
    bar_chart(out / "vector_latency.svg", f"Search latency per query, {largest} vectors, k={k_mid}", "ms",
              [(f"{r['method']} nprobe={r['nprobe']}" if r["nprobe"] != "" else "exact", r["mean_ms"], r["sd_ms"])
               for r in pick])
    bar_chart(out / "vector_recall.svg", f"IVF Recall@{k_mid}, {largest} vectors", "recall",
              [(f"nprobe={r['nprobe']}", r["recall"], 0.0) for r in pick if r["method"] == "ivf"])
    bar_chart(out / "vector_hybrid.svg", f"Hybrid search latency, {hybrid_n} rows", "ms",
              [(f"sel={r['selectivity']} k={r['k']}", r["mean_ms"], r["sd_ms"]) for r in hybrid_rows])
    print(json.dumps({"embedding": embedding, "hybrid": hybrid_rows}, indent=2))


if __name__ == "__main__":
    main()
