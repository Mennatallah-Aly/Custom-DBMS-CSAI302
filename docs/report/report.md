# CSAI 302 - Custom DBMS: Final Report

> Draft for the team to complete: section 9 (contributions) and the domain name in section 2
> are placeholders. All numbers below come from the CSV files in `benchmark_results/`.

## 1. Overview

The system is a small relational database built in stages. Each milestone adds one layer and
the last one uses all of them together:

| Stage | What it adds | Code | Detail |
|---|---|---|---|
| M1 | Pages, disk manager, buffer pool (LRU / FIFO), row and column layouts | `storage/` | README, `benchmark_results/m1/` |
| M2 | B+ tree, LSM tree, index manager, object store | `indexes/`, `storage/object_store.py` | README, `benchmark_results/m2/` |
| M3 | Catalog, vectorized operators, joins, optimizer, ORM, GROUP BY, TPC-H subset | `query/`, `benchmarks/tpch/` | README, `benchmark_results/m3/` |
| M4 | MVCC, two-phase locking, deadlock detection, WAL, ARIES recovery | `transactions/` | `docs/m4.md`, `benchmark_results/m4/` |
| M5 | Raft replication, sharding, replicas, failover | `distributed/` (PR #10) | `docs/m5.md`, `benchmark_results/m5/` |
| M6 | One entry point over M1-M5 on one dataset | `integration/` | `docs/m6.md`, `benchmark_results/m6/` |
| Bonus | Embeddings, IVF index, hybrid search | `vector/`, `integration/vectors.py` | `docs/vector.md`, `benchmark_results/vector/` |

The architecture diagram and the write, read and recovery paths are in
[`architecture.md`](architecture.md).

## 2. Design rationale (M6 and bonus)

**One entry point over the existing parts.** `IntegratedDB` connects the milestones without
rewriting them. M4 tables are the only source of truth. The B+ tree indexes and the IVF vector
index are derived data: they change only after a commit succeeds, and they are rebuilt from
the recovered tables when the database opens. This one rule is what makes crash recovery,
aborts and indexes agree with each other: there is never a second copy that can be ahead of
the log.

**Reads go through the M3 ORM.** A query opens a REPEATABLE READ snapshot, uses a B+ tree for
`==` and two-sided range filters, and hands the snapshot rows to the M3 engine. Joins,
aggregates and query plans therefore work the same on M4 tables and on the M5 cluster table.

**Vectors live outside the rows.** An M4 row is limited to one 4 KB page, so a 384-dim float
vector (1.5 KB) per version would not fit well. Each commit writes one vector segment to the M2
ObjectStore and stores only the segment id in the row, so a row and its vector commit together.

**Hybrid search filters first, then ranks.** Structured filters are usually more selective
and are already indexed. Few matches are ranked exactly; many go through IVF restricted to the
matches.

**Domain.** The demo uses a warehouse inventory schema (`integration/domain.py`: warehouse,
product, stock, shipment) as a placeholder. Only that file changes for another domain.

## 3. Implementation summary

- `integration/integrated_db.py`: `IntegratedDB`, `IntegratedTx` (records index and vector
  changes during a transaction), `IndexedQuerySet` (index-aware ORM query).
- `integration/adapters.py`: `SnapshotTable` (M4 snapshot as an M3 table) and `ClusterTable`
  (M5 cluster as an M3 table).
- `integration/vectors.py`, `vector/`: embedding, segments, IVF index, snapshot fingerprint.
- `query/engine.py`, `query/orm.py`: `aggregate`, `group_by`, `order_by`, `limit`.
- `integration/demo.py`: the end-to-end scenario (load, concurrent transfers, queries and
  joins, crash and recovery, node failure, hybrid search), with a self-check for each step.

Tests: 217 pass and 1 is skipped (`python -m pytest -q`). The skipped test needs M5 and runs
once PR #10 is merged; it passed in a local copy with M5 merged.

## 4. Experimental setup

| Item | Value |
|---|---|
| Machine | Intel Core, family 6 model 158, 12 logical CPUs |
| OS / Python | Windows 11 (10.0.26300), Python 3.13.12 |
| Seed | 302 for every generator and every k-means |
| Protocol | 1 warm-up run, then 5 timed runs; median and p95 reported; raw runs in `*_raw.csv` |
| Environment record | `*_environment.json` next to each result set |

Commands: `python -m benchmarks.tpch.bench_tpch --scale 10`, `python -m benchmarks.bench_m6`,
`python -m benchmarks.bench_vector`.

## 5. Results

### 5.1 M3 - TPC-H subset (scale 10: 1,500 customers, 15,000 orders, 60,000 line items)

Q1 (pricing summary), Q3 (shipping priority, two joins) and Q6 (revenue forecast). Every
result matched a plain-Python reference implementation.

| Query | RowLayout median ms | ColumnLayout median ms |
|---|---|---|
| Q1 | 877.9 | 1,871.2 |
| Q3 | 743.8 | 1,486.8 |
| Q6 | 523.5 | 1,458.2 |

### 5.2 M6 - integrated database

Concurrent stock transfers (SERIALIZABLE, each thread retries on abort; `m6_throughput.csv`):

| Threads | Transactions/s | Retries in last run |
|---|---|---|
| 1 | 74.6 | 0 |
| 2 | 118.5 | 0 |
| 4 | 174.6 | 0 |
| 8 | 203.1 | 3 |

Index lookup against full scan, `category == 'outdoor'` (`m6_scaling.csv`):

| Products | Matches | Index ms | Scan ms | Speed-up |
|---|---|---|---|---|
| 1,000 | 115 | 7.5 | 74.0 | 9.9x |
| 5,000 | 590 | 33.2 | 314.0 | 9.5x |
| 20,000 | 2,458 | 132.1 | 992.3 | 7.5x |

Reopen after a simulated crash (50 committed updates plus one unfinished transaction;
`m6_recovery.csv`): median 738.5 ms at 1,000 rows, 2,746.1 ms at 5,000 and 8,369.4 ms at
20,000. Every run checked that the unfinished update was undone.

End-to-end demo (2,000 products, MiniLM, 3-node cluster, run in a local copy with M5 merged):
99 transfers committed with total stock unchanged; recovery reopened in 4.9 s with committed
work kept and the unfinished transaction undone; after the leader node was stopped, leadership
moved from node 0 to node 1 and the cluster table was still readable (55.7 ms); the hybrid query
returned the same answer before and after the crash.

### 5.3 Bonus - vector search

Full tables in [`docs/vector.md`](../vector.md). Main points: 239.5 texts/s embedding on CPU;
at 50,000 vectors IVF with nprobe=4 keeps recall@10 at 1.00 and takes 0.91 ms against 12.96 ms
for exact search; hybrid search at 10,000 rows takes 8.6 ms (1% selectivity, exact ranking),
67 ms (10%) and 295 ms (50%) per query with recall@10 of 1.00.

## 6. Analysis

- **Write cost is set by M4, not by the integration layer.** Profiling a 2,000-row load
  showed `fsync` taking 5.9 s of 9.4 s: M4 stores one row per page, and once the 64-frame buffer
  pool is full every eviction writes and syncs a page (about 5 ms per inserted row). The
  integration code itself added negligible time. This is why the M6 benchmark stops at 20,000
  rows (55 s to load).
- **Throughput scales sub-linearly with threads.** Going from 1 to 8 threads gives 2.7x. The
  transfers write shared stock rows, so 2PL locks and the single WAL serialise part of the work;
  at 8 threads conflicts start to cause retries.
- **Indexes give about 10x on selective filters.** The gap narrows as the result grows (7.5x at
  2,458 matches) because each match still costs one M4 page read.
- **Recovery time grows linearly with table size** (about 0.42 ms per row at 20,000): the
  replayed log is small, but reopening rebuilds every derived index from a full table scan.
  Persisting B+ tree snapshots with a fingerprint, as the vector index already does, would cut
  this.
- **ColumnLayout is about 2x slower than RowLayout on these queries.** All three queries read
  many columns of every row and the aggregate path materialises whole rows, so the column
  layout pays one read per column without the benefit of skipping columns. We did not profile
  this further; at scale 1 Q6 was faster on ColumnLayout (146 ms against 271 ms), so the
  difference depends on data size.
- **Hybrid search cost is in the filter, not the vectors** (see `docs/vector.md`).

## 7. Limitations

- M4 tables and the M5 cluster are separate stores; a transaction cannot span both.
- Vector segments are never deleted (the ObjectStore has no delete).
- `IntegratedDB.query()` is not safe to call from several threads at once; transactions are.
- Range filters with only one bound scan instead of using the index.
- TPC-H Q1 omits `sum_charge` because the engine has no arithmetic expressions in aggregates.
- The demo domain is a placeholder (section 2).
- Data is synthetic, which makes vector clusters tighter than real text would.

## 8. How to reproduce

```
python -m pytest -q
python -m integration.demo            # full scenario, MiniLM; add --quick for a 1-minute offline run
python -m benchmarks.tpch.bench_tpch --scale 10
python -m benchmarks.bench_m6
python -m benchmarks.bench_vector
```

## 9. Team contributions

_To be filled in by the team._

| Member | Milestones / parts |
|---|---|
| | |

## 10. References

- Mohan et al., *ARIES: A Transaction Recovery Method Supporting Fine-Granularity Locking*, ACM TODS 1992.
- Ongaro and Ousterhout, *In Search of an Understandable Consensus Algorithm (Raft)*, USENIX ATC 2014.
- Comer, *The Ubiquitous B-Tree*, ACM Computing Surveys 1979.
- O'Neil et al., *The Log-Structured Merge-Tree (LSM-Tree)*, Acta Informatica 1996.
- Jégou, Douze and Schmid, *Product Quantization for Nearest Neighbor Search* (IVF indexing), IEEE TPAMI 2011.
- Reimers and Gurevych, *Sentence-BERT*, EMNLP 2019; model card `sentence-transformers/all-MiniLM-L6-v2`.
- TPC Benchmark H Standard Specification, Transaction Processing Performance Council.
