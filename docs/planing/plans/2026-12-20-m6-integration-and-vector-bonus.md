# M6 Integration + Vector Bonus Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an `IntegratedDB` that runs M1-M5 together on one domain dataset, plus TPC-H Q1/Q3/Q6 evidence and an IVF vector-search bonus with hybrid search and evaluation.

**Architecture:** Thin adapters expose M4 transaction snapshots (and M5 cluster data) to the existing M3 catalog/engine/ORM. M2 indexes and the IVF index are derived data: updated only after commit and rebuilt from recovered M4 tables on open. Vectors live in M2 ObjectStore segments; M4 rows hold only the segment id.

**Tech Stack:** Python 3.13, numpy, pytest, sentence-transformers (`all-MiniLM-L6-v2`), matplotlib for charts.

**Spec:** `docs/superpowers/specs/2026-12-20-m6-integration-and-vector-bonus-design.md`

## Global Constraints

- NEVER `git commit`, `git push`, merge, or open PRs. Every "Leave uncommitted" step means: run `git status --short` and confirm the new files show as changed/untracked. The team commits.
- No new dependencies; no faiss/hnswlib; no SQL parser.
- Do not change M4 or M5 internals (`transactions/`, `distributed/`) beyond what a task names.
- All 163 existing tests (149 on main + 14 M5) must stay green.
- Test command (Windows temp dir is locked): `python -m pytest -q --no-header -p no:cacheprovider --basetemp="C:/Users/HD  TECH/AppData/Local/Temp/claude/s/545182148009/scratchpad/pt/<name>" <path>`
- Benchmarks: declared machine/OS/seed/dataset/concurrency/command; warm-up then 5 measured runs; ms + throughput, median + p95; raw CSV + chart under `benchmark_results/`.
- Embedding model id: `sentence-transformers/all-MiniLM-L6-v2`, 384 dims, normalized vectors; manifest records model id, revision hash, dimension, source.
- Domain placeholder: Warehouse; all domain data comes only from `integration/domain.py`.
- Tasks 9-10 need M5 on main: the team merges PR #10 and pulls first. Check with `python -c "import distributed"`.

## Review Focus

1. A query on an indexed column with a value never inserted returns `[]`, not an error. Test: Task 4 `test_index_lookup_missing_key_returns_empty`.
2. A transaction that raises inside `with idb.transaction()` leaves both indexes and vector index unchanged. Test: Task 4 `test_rollback_leaves_index_clean`, Task 8 `test_rollback_leaves_vectors_clean`.
3. Hybrid search where filters match fewer than k rows returns all of them (fewer than k), not padding or an exception. Test: Task 8 `test_hybrid_fewer_than_k_matches`.
4. A vector snapshot that is stale (rows changed after it was saved) is ignored and the index rebuilt. Test: Task 8 `test_stale_snapshot_triggers_rebuild`.
5. `group_by` on an empty filtered result returns `[]`. Test: Task 1 `test_aggregate_empty_result`.

---

### Task 1: M3 GROUP BY / ORDER BY / LIMIT

**Files:**
- Modify: `query/engine.py`, `query/orm.py`
- Test: `tests/m3/test_group_by.py`

**Interfaces:**
- Produces: `QueryEngine.aggregate(table_name: str, group_by: list[str], aggregates: list[tuple[str, str, str]], filter_conditions=None) -> list[tuple]` where each aggregate is `(func, column, alias)`, func in `{"sum","count","avg","min","max"}`; `column` may be `"*"` only for count. Rows are `group values + aggregate values`, sorted by group values. Sets `last_query_plan`.
- Produces: `QuerySet.group_by(*cols)`, `QuerySet.aggregate(*specs) -> list[tuple]`, `QuerySet.order_by(*cols)` (prefix `-` = descending; column may be a selected column or an aggregate alias), `QuerySet.limit(n: int)` (n >= 0, else `ValueError`). `all()` honours order_by/limit.

- [ ] **Step 1: Write failing tests** in `tests/m3/test_group_by.py` using the in-memory `RowLayout` fixture style from `tests/m3/test_orm.py` with rows `(flag, qty, price)`: `("A",1,10.0),("A",2,20.0),("R",3,30.0)`.
  - `test_group_by_sum_count`: `orm.table("t").group_by("flag").aggregate(("sum","qty","s"),("count","*","n"))` == `[("A",3,2),("R",3,1)]`
  - `test_avg_min_max`: avg price for A == 15.0, min 10.0, max 20.0
  - `test_order_by_desc_limit`: `.select("qty").order_by("-qty").limit(2).all()` == `[(3,),(2,)]`
  - `test_order_by_alias`: grouping then `.order_by("-s")` sorts groups by alias
  - `test_aggregate_empty_result`: filter `qty > 99` then aggregate == `[]`
  - `test_bad_aggregate_rejected`: func `"median"` and unknown column raise `ValueError`
- [ ] **Step 2: Run** the test file. Expected: FAIL (`AttributeError: group_by`).
- [ ] **Step 3: Implement** `aggregate` in `query/engine.py`: scan required columns batch-wise through existing `vectorized_filter`, accumulate per-group with a dict of running sums/counts/min/max; reuse the existing validation of `filter_conditions`. Add ORM methods; order_by/limit apply in Python after `select`/`aggregate`.
- [ ] **Step 4: Run** test file and `tests/m3`. Expected: all PASS.
- [ ] **Step 5: Leave uncommitted.**

### Task 2: TPC-H subset Q1, Q3, Q6

**Files:**
- Create: `benchmarks/tpch/__init__.py`, `benchmarks/tpch/generate.py`, `benchmarks/tpch/queries.py`, `benchmarks/tpch/bench_tpch.py`
- Test: `tests/m3/test_tpch_subset.py`

**Interfaces:**
- Consumes: Task 1 ORM methods.
- Produces: `generate(scale: float, seed: int = 302) -> dict[str, tuple[list[str], list[tuple]]]` for tables `customer(c_custkey,c_mktsegment)`, `orders(o_orderkey,o_custkey,o_orderdate,o_shippriority)`, `lineitem(l_orderkey,l_quantity,l_extendedprice,l_discount,l_tax,l_returnflag,l_linestatus,l_shipdate)`; dates are ints `YYYYMMDD`; `scale=1.0` → 6,000 lineitem rows (default bench scale 10 → ~60k).
- Produces: `q1(orm)`, `q3(orm, engine)`, `q6(orm)` in `queries.py`, and `reference_q1/q3/q6(tables)` in plain Python. Parameters: Q1 `l_shipdate <= 19980902`; Q3 segment `"BUILDING"`, date `19950315`, top 10 by revenue desc; Q6 shipdate in `[19940101, 19950101)`, discount `0.05..0.07`, quantity `< 24`.

- [ ] **Step 1: Write failing tests:** for both `RowLayout` and `ColumnLayout` at `scale=0.2, seed=1`: `test_q1_matches_reference`, `test_q3_matches_reference`, `test_q6_matches_reference` (floats compared with `pytest.approx(rel=1e-9)`), and `test_generator_is_deterministic` (same seed → identical rows).
- [ ] **Step 2: Run.** Expected: FAIL (module missing).
- [ ] **Step 3: Implement** generator (`random.Random(seed)`), queries via ORM (Q3 uses `engine.join` hash join, then group/aggregate/order/limit), references with loops.
- [ ] **Step 4: Implement** `bench_tpch.py` (`python -m benchmarks.tpch.bench_tpch --scale 10 --runs 5`): warm-up + 5 runs per query and layout; writes `benchmark_results/m3/tpch_raw.csv` and `tpch_summary.csv` (median/p95 ms) plus a chart via `benchmarks/charts.py`.
- [ ] **Step 5: Run** tests (PASS) and the bench at `--scale 1 --runs 2` as a smoke check (writes CSVs).
- [ ] **Step 6: Leave uncommitted.**

### Task 3: Snapshot adapter

**Files:**
- Create: `integration/__init__.py`, `integration/adapters.py`
- Test: `tests/m6/test_adapters.py`

**Interfaces:**
- Consumes: `transactions.Database`, `Transaction.scan(table) -> [(row_id, values)]`, `Database.table_columns(name)`.
- Produces: `SnapshotTable(tx: Transaction, table: str, row_ids: list[int] | None = None)` with `.columns: tuple[str,...]` (prefixed by `"row_id"`), `__len__`, `scan(columns=None) -> Iterator[tuple]`. `row_ids` restricts the scan to those rows (used for index lookups).

- [ ] **Step 1: Write failing tests:** `test_snapshot_registers_in_catalog_and_selects` (ORM filter over adapter gives committed rows); `test_snapshot_isolation` (rows inserted by another tx after the snapshot tx began are invisible); `test_row_ids_restrict_scan`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** with `tx.scan` once per adapter (cache rows); project columns by index.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Leave uncommitted.**

### Task 4: IntegratedDB core (M1+M2+M3+M4)

**Files:**
- Create: `integration/integrated_db.py`
- Test: `tests/m6/test_integrated_db.py`

**Interfaces:**
- Consumes: Task 3 `SnapshotTable`; `indexes.IndexManager` with a `BPlusTree` (`preferred_index="bplus"`); M3 `Catalog`, `QueryEngine`, `ORM`.
- Produces: `IntegratedDB(path: str | Path, cluster=None)`; context manager; `.close()`; `.db` (the M4 `Database`).
  - `create_table(name, columns, index_on: tuple[str,...] = ())`; index metadata persisted in `path/integration.json`.
  - `transaction(isolation=None)` → context yielding `IntegratedTx` with `insert/update/delete/get/scan` delegating to M4 and recording index deltas; deltas applied after successful commit only.
  - `query(table) -> IndexedQuerySet` (subclass of `QuerySet`): on `all()`/`aggregate()`, if a filter is `==` or a range pair on an indexed column, fetch row ids from the index and build `SnapshotTable(..., row_ids)`; otherwise full snapshot. Uses a fresh read-only tx per query.
  - `explain() -> str`: M3 plan text, prefixed with `IndexLookup(table.column)` when an index was used.
  - Index keys map to `list[int]` row ids (read-modify-write on insert/delete).
  - On open: rebuild every index from a full scan of its table.

- [ ] **Step 1: Write failing tests:** `test_index_used_for_equality` (explain contains `IndexLookup`), `test_index_range_lookup`, `test_index_lookup_missing_key_returns_empty`, `test_update_moves_index_key`, `test_delete_removes_index_key`, `test_rollback_leaves_index_clean` (exception inside `with idb.transaction()` → indexed query returns old result), `test_crash_reopen_rebuilds_index` (`idb.db.simulate_crash()`, reopen, same query results), `test_unindexed_filter_falls_back_to_scan`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** file and full suite. Expected: PASS, existing tests untouched.
- [ ] **Step 5: Leave uncommitted.**

### Task 5: Warehouse domain generator

**Files:**
- Create: `integration/domain.py`
- Test: `tests/m6/test_domain.py`

**Interfaces:**
- Produces: `SCHEMA: dict[str, tuple[str,...]]` for `warehouse(id,city)`, `product(id,name,category,description,price)`, `stock(product_id,warehouse_id,qty)`, `shipment(id,product_id,warehouse_id,qty,status,day)`; `INDEXES = {"product": ("category",), "stock": ("product_id",), "shipment": ("status",)}`; `generate(n_products: int, seed: int = 302) -> dict[str, list[tuple]]`; `load(idb, data, batch=500)`. Descriptions are templated sentences from per-category vocabularies (≥8 categories) so semantic queries are meaningful.

- [ ] **Step 1: Failing tests:** determinism by seed; row counts (`warehouse` 10, `stock` = products × 3, `shipment` = products × 2); `load` into `IntegratedDB` then `query("product").filter("category","==",X)` returns the generated count.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Leave uncommitted.**

### Task 6: Exact and IVF vector indexes

**Files:**
- Create: `vector/__init__.py`, `vector/exact.py`, `vector/ivf.py`
- Test: `tests/vector/test_ivf.py`

**Interfaces:**
- Produces: `exact_top_k(matrix: np.ndarray, ids: np.ndarray, query: np.ndarray, k: int) -> list[tuple[int, float]]` (cosine on normalized vectors, score desc, ties by id).
- Produces: `IVFIndex(dim: int, nlist: int = 64, nprobe: int = 8, seed: int = 302)`: `train(vectors)`, `add(ids, vectors)`, `remove(ids)`, `search(query, k, nprobe=None, allowed: set[int] | None = None) -> list[tuple[int,float]]`, `__len__`, `to_bytes() -> bytes`, `IVFIndex.from_bytes(b)`, `needs_retrain -> bool` (row count ≥ 2× count at last train). Training: k-means, 10 iterations, `nlist = min(nlist, n)`.

- [ ] **Step 1: Failing tests** on seeded random clustered data (5,000 × 32): `test_recall_at_10_above_0_9` (nprobe=8 vs `exact_top_k`, mean over 50 queries ≥ 0.9), `test_add_remove` (removed id never returned), `test_update_is_remove_add`, `test_roundtrip_bytes` (same search results), `test_allowed_filter`, `test_needs_retrain`, `test_k_larger_than_index`.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement** with numpy (centroid assignment by argmax dot product; lists as dict[int, list[int]] + id→vector store). **Step 4: Run** → PASS.
- [ ] **Step 5: Leave uncommitted.**

### Task 7: Embedding pipeline and vector segments

**Files:**
- Create: `vector/embed.py`, `vector/segments.py`
- Test: `tests/vector/test_embed_segments.py`

**Interfaces:**
- Produces: `Embedder` protocol `.embed(texts: list[str]) -> np.ndarray` (float32, normalized, shape (n, dim)), `.manifest -> dict` keys `model_id, revision, dimension, source`. `MiniLMEmbedder()` (sentence-transformers; revision from the loaded model's config/commit hash). `HashEmbedder(dim=64)` deterministic, for tests.
- Produces: `SegmentStore(object_store: ObjectStore)`: `write(ids: list[int], vectors: np.ndarray) -> str` (one object per batch: header + int64 ids + float32 matrix), `read(segment_id) -> tuple[np.ndarray, np.ndarray]`.

- [ ] **Step 1: Failing tests:** `HashEmbedder` deterministic and normalized; segment round-trip equals input; `test_minilm_manifest` marked `@pytest.mark.skipif` when the model is not cached (checks dimension 384 and model id).
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Run once** `python -c "from vector.embed import MiniLMEmbedder; MiniLMEmbedder()"` to download the model (needs network; Hugging Face is reachable).
- [ ] **Step 6: Leave uncommitted.**

### Task 8: Vector maintenance and hybrid search in IntegratedDB

**Files:**
- Modify: `integration/integrated_db.py`
- Test: `tests/m6/test_semantic.py`

**Interfaces:**
- Consumes: Tasks 4, 6, 7.
- Produces: `create_table(..., embed_column: str | None = None)` adds hidden column `vec_segment` to the M4 table; `IntegratedDB(path, cluster=None, embedder: Embedder | None = None)`.
  - On commit: embed new/updated texts in one batch, write one segment, set `vec_segment` on those rows inside the same tx before commit; index updates (add/remove) applied after commit.
  - `semantic(table, text, k, filters=()) -> list[tuple[row, float]]`: filters through the indexed query path; if matches ≤ `max(10*k, 200)` → exact over matches; else IVF with `allowed`, doubling nprobe until k results or nprobe ≥ nlist.
  - Snapshot: `save_vector_snapshot()` writes `IVFIndex.to_bytes()` to ObjectStore; manifest in `integration.json` stores object id, row count and max row id of the table. On open, load if manifest matches current table, else rebuild from rows' segments (retrain).

- [ ] **Step 1: Failing tests** (with `HashEmbedder`): `test_semantic_returns_top_match`, `test_hybrid_respects_filter`, `test_hybrid_fewer_than_k_matches`, `test_update_text_changes_vector`, `test_delete_removes_vector`, `test_rollback_leaves_vectors_clean`, `test_crash_reopen_restores_semantic`, `test_stale_snapshot_triggers_rebuild`, `test_snapshot_load_equals_rebuild`.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** file + full suite → PASS.
- [ ] **Step 5: Leave uncommitted.**

### Task 9: M5 cluster tables in the catalog (needs PR #10 merged)

**Files:**
- Modify: `integration/adapters.py`, `integration/integrated_db.py`
- Test: `tests/m6/test_cluster_integration.py`

**Interfaces:**
- Consumes: `distributed.Cluster`, `Cluster.scan()`, `Cluster.transact`, `Write(key, text, vector)`.
- Produces: `ClusterTable(cluster)` with columns `("key","value")`, `scan(columns=None)`; `IntegratedDB.query("cluster")` available when `cluster` is passed; joins via `idb.engine.join("stock", "cluster", "product_id", "key")` style (key strings: the test writes keys equal to stringified ids and compares accordingly).

- [ ] **Step 1: Failing tests** (module guarded with `if __name__ == "__main__"`-safe fixtures as in `tests/test_m5_distributed.py`): `test_cluster_rows_queryable_via_orm`, `test_join_local_and_cluster`, `test_query_after_leader_stop` (`stop_node(leader)`, query still returns rows).
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Leave uncommitted.**

### Task 10: End-to-end demo

**Files:**
- Create: `integration/demo.py`
- Test: `tests/m6/test_demo.py`

**Interfaces:**
- Produces: `run(path: Path, n_products: int = 2000, embedder=None, with_cluster: bool = True) -> dict` with keys `loaded, transactions, queries, plan, recovery, failover, semantic`; `python -m integration.demo` prints each step and exits non-zero on a wrong result.
- Steps: load Warehouse data; 4 threads doing stock transfers (sum of `qty` conserved); indexed query + join + `explain()`; TPC-H-style aggregate (`shipment` group by status); `simulate_crash()` mid-transfer, reopen, sum conserved and committed rows present; cluster leader stop + failover (if `with_cluster`); hybrid search "waterproof outdoor gear" filtered by category.

- [ ] **Step 1: Failing test:** `test_demo_runs_small` (`n_products=200`, `HashEmbedder`, `with_cluster=False` unless `distributed` imports) asserts every key present and `recovery["conserved"] is True`.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** test and `python -m integration.demo` → PASS / exit 0.
- [ ] **Step 5: Leave uncommitted.**

### Task 11: M6 and vector benchmarks

**Files:**
- Create: `benchmarks/bench_m6.py`, `benchmarks/bench_vector.py`
- Output: `benchmark_results/m6/*.csv|png`, `benchmark_results/vector/*.csv|png`

**Interfaces:**
- Consumes: `benchmarks` existing `measure`/`mean` helpers and `charts.bar_chart`; Tasks 4-10.
- Produces: `bench_m6`: transaction throughput (1/2/4/8 threads), indexed vs scan query latency, scalability rows 1k/10k/100k, crash recovery time, M5 failover time (3 and 5 nodes). `bench_vector`: vector counts 1k/10k/50k; k 1/10/50; nprobe 1/4/8/16/32; filter selectivity 1%/10%/50%; Recall@k, median/p95 latency, build time, index bytes, peak memory (`tracemalloc`), embedding time (MiniLM) separate from search time. Each writes a header CSV row with machine, OS, Python, seed, command.

- [ ] **Step 1: Implement** both scripts with `--quick` flag (small sizes, 2 runs) for smoke tests.
- [ ] **Step 2: Run** `python -m benchmarks.bench_m6 --quick` and `python -m benchmarks.bench_vector --quick`. Expected: CSVs + PNGs written, no errors.
- [ ] **Step 3: Run full** benchmarks in the background; record runtimes.
- [ ] **Step 4: Leave uncommitted.**

### Task 12: Staged layout, docs, report, cleanup

**Files:**
- Move: root `test_*.py` → `tests/m1/` or `tests/m2/`; `tests/test_m1.py` → `tests/m1/`, etc.; `tests/m3` stays; new `tests/m4`, `tests/m5`, `tests/m6`, `tests/vector`.
- Move: `benchmarks/benchmark_results/*` into `benchmark_results/` (merge per milestone).
- Create: `docs/m6.md`, `docs/vector.md`, `docs/report/report.md`, `docs/report/architecture.md` (Mermaid diagram).
- Modify: `README.md` ("Run every stage" table: tests, benchmarks, demo per milestone), benchmark scripts' output paths if moved.

- [ ] **Step 1: Move files** with plain `mv` (not `git mv`, so the team's git index stays untouched; git detects the renames when they stage). Fix imports/paths.
- [ ] **Step 2: Run** full suite. Expected: same test count as before moves + new tests, all PASS.
- [ ] **Step 3: Write docs and report** following the PDF structure: design rationale, implementation, experiments, timings, results, analysis, limitations (separate M4/M5 stores, no segment GC, Warehouse placeholder), team contributions (left for team), references; ORM grammar documented (operators, validation, no evaluation of values).
- [ ] **Step 4: Run** `/simplify` on all changed code; re-run full suite.
- [ ] **Step 5: Leave uncommitted;** list for the team what to commit and the final tag to create.
