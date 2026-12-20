# M6 Integration + Vector Search Bonus: Design

Status: draft for team approval. Date: 2026-12-20. Not committed: the team commits it.

## Intent

Finish CSAI 302 so that every rubric line has code, tests and evidence behind it:
close the M3 gaps, build M6 (the integrated system, benchmarks, report) and earn the
2 bonus marks (embeddings + ANN index, hybrid search + evaluation). Deadline: Week 14
submission, Week 15 discussion.

## Goals

1. One entry point, `IntegratedDB`, that uses M1-M5 together on one domain dataset.
2. M3 TPC-H evidence: a declared subset (Q1, Q3, Q6) on a seeded generator, timed.
3. An end-to-end demo script plus automated tests that a grader can rerun with one command.
4. Bonus: a disclosed embedding pipeline, our own IVF index, hybrid search, Recall@k and latency against exact top-k.
5. Benchmarks under the course protocol, a formal report, README, architecture diagram, and a staged repo layout.

## Non-goals

- A SQL parser. The rubric accepts "SQL-like grammar or ORM interface"; we document the ORM.
- Rewriting M4 or M5 internals. M5 nodes do not run M4 (option B, rejected).
- faiss/hnswlib or any external ANN library.
- Garbage collection of old vector segments (noted as a limitation).

## Anti-goals

- Any change that breaks the 163 existing tests (149 on main + 14 from M5).
- A demo that only calls each milestone in turn without shared data (option C).
- Commits, pushes or PRs by anyone other than the team.

## Constraints (from the code)

- M3 `Catalog.register_table` accepts any object with `.columns`, `__len__`, `.scan(columns=None)`.
- M3 has no GROUP BY, ORDER BY or LIMIT; Q1 and Q3 need them.
- M4 stores a row's whole version chain as JSON in one 4 KB page, so large fields overflow on update.
- M4 already uses M1's DiskManager and BufferPoolManager.
- M2 `IndexManager` maps key -> value with B+ tree / LSM selection; indexes are in memory.
- M2 `ObjectStore` writes one immutable file per object, with no delete.
- M5 `Cluster`: 1-15 nodes, 1-256 shards, vector dimension 1-64; records are (key, text, vector).
- Python 3.13, numpy, sentence-transformers and torch installed; Hugging Face is reachable.

## Approaches considered

| | Approach | Trade-off | Decision |
|---|---|---|---|
| A | `IntegratedDB` over existing parts; adapters feed M4 snapshots and M5 data to the M3 engine | Small, reuses everything; M4 and M5 stay separate stores joined at the query layer | **Picked by the team** |
| B | Every M5 node runs an M4 database | Most complete; rewrites M5 core, risks its tests, unlikely by Week 14 | Rejected |
| C | Script calling each milestone | Cheapest; parts share no data, weak on the 3-mark scenario line | Rejected |

Bonus index: IVF-Flat (k-means centroids + inverted lists) in numpy, picked over HNSW
because inserts/deletes and persistence are simple and pure-Python graph search is slow.
Team agreed.

## Design

### Domain

The team has not named its declared domain yet. Placeholder (builder's call): **Warehouse**,
which matches the M5 `sku`/`inventory` demo. All domain data comes from one seeded
generator module, so changing domain means replacing that module only.

Warehouse tables: `warehouse(id, city)`, `product(id, name, category, description, price)`,
`stock(product_id, warehouse_id, qty)`, `shipment(id, product_id, warehouse_id, qty, status, day)`.
`product.description` is the text that gets embedded.

### New package `integration/`

- `adapters.py`
  - `SnapshotTable(db, table, tx)`: exposes an M4 table at a transaction snapshot as an M3 storage object (`columns`, `__len__`, `scan(columns)`).
  - `ClusterTable(cluster)`: exposes M5 `Cluster.scan()` as an M3 table with columns `key, value`.
- `integrated_db.py`: `IntegratedDB(path, cluster=None)`
  - `create_table(name, columns, index_on=())` creates the M4 table and an M2 `IndexManager` per indexed column (key -> list of row ids).
  - `transaction()`: context manager over an M4 transaction. Writes are buffered as index deltas and applied to the M2 indexes and the vector index **only after commit**. Rollback leaves them untouched.
  - `query(table)`: returns an M3 `QuerySet` over a fresh committed snapshot. Equality and range filters on an indexed column use the index to fetch row ids first, then the rest of the filters run in the M3 engine.
  - `explain(...)`: delegates to M3 plans and adds "index lookup" when used.
  - On open: M4 runs its own recovery; then M2 indexes and the vector index are rebuilt from the recovered tables (they are derived data).
  - `cluster`: optional M5 cluster, registered in the same catalog via `ClusterTable`, so ORM joins can mix local and distributed tables.
- `demo.py` (`python -m integration.demo`): load data, run concurrent transactions, queries/joins/plans, `simulate_crash()` + recovery check, M5 leader kill + failover, hybrid vector search. Each step prints evidence and fails loudly on a wrong result.

### M3 additions

- `QueryEngine.aggregate(table, group_by, aggregates, filter_conditions)` with sum/count/avg/min/max, vectorized in numpy.
- `QuerySet.group_by(...)`, `.aggregate(...)`, `.order_by(...)`, `.limit(n)`.
- `benchmarks/tpch/` seeded generator (customer, orders, lineitem) at a stated scale (default ~60k lineitem rows); Q1, Q3 and Q6, results checked against a plain-Python reference.
- ORM input validation documented: allowed operators, unknown columns rejected, values never evaluated.

### Bonus: vector search

- `vector/embed.py`: `sentence-transformers/all-MiniLM-L6-v2`, 384 dims, normalized. Records model id, revision hash, dimension and source in a manifest. Embedding time is measured separately from search time.
- Storage: each committed batch of vectors is written as one M2 `ObjectStore` segment (packed float32 plus row ids). The M4 row stores only the segment id. This keeps rows small, so M4 updates never overflow.
- `vector/ivf.py`: `IVFIndex(nlist, nprobe)`: k-means training, `add`, `remove`, `search(q, k)`. Updates are remove + add. It retrains when the row count doubles since the last training.
- `vector/exact.py`: brute-force top-k, used as ground truth.
- Hybrid search in `IntegratedDB.semantic(table, text, k, filters)`: run the structured filters first. If few rows match, rank them exactly; otherwise search IVF and post-filter, widening `nprobe` until k results pass.
- Persistence and crash: the index snapshot (centroids and lists) is saved as an ObjectStore object, with a manifest naming the table commit point. On open, a matching snapshot is loaded; otherwise the index is rebuilt from the recovered rows and their segments. Rebuild time is reported.
- Evaluation (`benchmarks/bench_vector.py`): vector counts 1k/10k/50k; k = 1, 10, 50; nprobe sweep; filter selectivity 1%, 10% and 50%. It reports Recall@k, latency median/p95, build time, index size on disk, peak memory (tracemalloc), and embedding time.

### Benchmarks and measurement protocol

All new benchmarks follow the course protocol: declared machine, OS, seed, dataset, concurrency
and command; warm-up then 5 measured runs; ms and throughput, median and p95; raw CSVs,
tables and charts (existing `benchmarks/charts.py`).
New M6 benchmarks: end-to-end transaction throughput, query latency with and without indexes, scalability (rows 1k -> 100k; M5 nodes 3 -> 5), crash recovery time, failover time.

### Staged layout (last step, mechanical)

Keep Python packages where they are, since moving them breaks imports and team history. Organize by milestone around them:
`tests/m1..m6/`, with the root legacy tests moved into `tests/m1` and `tests/m2`;
`benchmarks/m1..m6/`; one `benchmark_results/m1..m6/` tree, merging the two existing ones;
`docs/m1..m6.md`; `docs/report/` for the formal report and diagram. README gets a "how to run every stage" table.

### Report

`docs/report/report.md` (exportable to PDF), following the PDF's required structure: design rationale,
implementation, experiments, timings, results, analysis, limitations, team contributions, references.
Team contributions and the final tag are the team's to fill in and create.

## Testing

- `tests/m6/`: adapter snapshot isolation, index maintained only after commit, rollback leaves the indexes clean, crash then reopen restores indexes, local+cluster join.
- `tests/m3/`: Q1/Q3/Q6 against the reference; group_by/order_by/limit.
- `tests/vector/`: IVF recall >= 0.9 at a stated nprobe on seeded data; insert/update/delete correctness; snapshot reload equals rebuild. Unit tests use a deterministic hash embedder, so they run without the model download.
- The full suite stays green, including the 163 existing tests.

## Left to the builder

File-level structure inside each module, the exact IVF `nlist` default, the dataset scale, chart styling.

## Open for the team

- The declared domain name (Warehouse is a placeholder).
- Team contribution statement and final repo tag.
