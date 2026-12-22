# CSAI 302 – Custom DBMS: Final Report

## Abstract

We built a small relational database management system in Python without using any external
database engine. It provides page-based persistent storage, row and column layouts, a buffer
pool, B+ tree and LSM tree indexes, an ORM-based query engine with a basic cost-based join
optimizer, MVCC transactions with ARIES recovery, a sharded and replicated layer using Raft,
and vector search. One integrated interface connects these parts over a warehouse inventory
workload. Correctness is checked by automated tests; performance is measured with repeatable,
seeded benchmarks.

## 1. Objectives, requirements and scope

Objectives: (1) implement each database component ourselves, (2) integrate them into one system,
(3) show correctness with tests and failure injection, (4) compare measured performance with a
baseline.

| Area | Supported scope |
|---|---|
| Language | Python 3.11+; NumPy for vectorized operators and vectors |
| Storage | 4 KB pages; append-only row and column layouts; object store |
| Queries | Structured ORM filters, projection, joins, grouping, ordering, limit; no SQL parser |
| TPC-H | Q1, Q3, Q6 on a seeded TPC-H-style generator (not `dbgen`) |
| Transactions | Read uncommitted, read committed, repeatable read (snapshot), serializable |
| Crash model | Process/OS crash; media failure is out of scope |
| Distributed | Fixed membership; 1, 3 or 5 local processes; crash-stop and crash-restart |

Assumptions: synthetic data, a single host, and one live database instance per directory.

## 2. Architecture

| Stage | Adds | Code |
|---|---|---|
| M1 | Pages, disk manager, buffer pool, layouts | `storage/` |
| M2 | B+ tree, LSM tree, index manager, object store | `indexes/`, `storage/object_store.py` |
| M3 | Catalog, operators, joins, optimizer, ORM | `query/` |
| M4 | MVCC, locking, WAL, recovery | `transactions/` |
| M5 | Raft replication, shards, replicas, failover | `distributed/` |
| M6 | One entry point over M1–M5 | `integration/` |
| Bonus | Embeddings, IVF index, hybrid search | `vector/` |

Diagrams and the write, read and recovery paths are in [`architecture.md`](architecture.md).

### Design decisions and alternatives

- **M4 tables are the only source of truth.** B+ tree and IVF indexes are derived, updated after
  commit and rebuilt on open. The alternative, logging index changes, would add recovery work
  and allow an index to disagree with the log.
- **One row version chain per page in M4.** Simpler and safer undo with full page images, at the
  cost of space, log size and write speed.
- **Vectors stored outside rows.** Rows hold a segment id; large vectors would not fit well in a
  4 KB page with several versions.
- **ORM instead of a SQL parser.** Values are compared and never evaluated, so there is no
  injection surface.
- **One Raft log entry per cross-shard write batch.** Consensus-based commit is used instead of
  a separate two-phase commit protocol.
- **Hybrid search filters first, then ranks**, because structured filters can use an index.

## 3. Implementation

### M1 – Storage engine
`DiskManager` reads and writes fixed 4 KB pages. `SlottedPage` has a binary header and a slot
directory, with record deletion and compaction. `BufferPoolManager` manages frames with pin
counts, dirty tracking and pluggable `LRUPolicy` / `FIFOPolicy`. `RowLayout` stores one record
per row; `ColumnLayout` stores one page stream per column. Page zero names the committed page
groups, so readers only see complete groups. The buffer pool is used by M4 tables and B+ tree
persistence; the two layouts read through the disk manager directly.

### M2 – Indexing
The B+ tree supports insert, delete, point and range search, and is saved and loaded through the
buffer pool. The LSM tree uses a skip-list MemTable, immutable slotted-page SSTables published
by rename, and compaction. `IndexManager` chooses an index from the read/write ratio and always
uses the B+ tree for ranges. `ObjectStore` writes each large object to its own checksummed
pages, with optional caller-supplied `encrypt` / `decrypt` hooks. The integrated database fixes
its secondary indexes to the B+ tree.

### M3 – Query processing
A catalog registers tables. The ORM builds structured queries for the engine, which runs
NumPy batch filtering and projection, nested-loop, hash and vectorized joins, and grouped
aggregates. The optimizer estimates nested-loop cost as L×R and hash cost as L+R rows and picks
the lower one. `explain()` prints the plan tree.

### M4 – Transactions and recovery
Each version records `xmin`, `xmax` and values. Writers hold exclusive row locks until commit
or abort; readers use MVCC without locks. A wait-for graph detects deadlocks and aborts the
youngest transaction. Serializable validates read rows and scanned tables at commit. The WAL
holds CRC32-protected records and is forced before any data page is written. Recovery runs
ARIES analysis, redo and undo with compensation records; checkpoints are stop-the-world.
Details: [`m4.md`](../m4.md).

### M5 – Distributed layer
Keys are hashed to shards, each replicated on consecutive nodes. Peers persist term, vote, log
and commit index. A write batch is one log entry, committed on majority acknowledgement and
applied through local M4 transactions. Each shard returns its exact top-k and the coordinator
merges them. The coordinator triggers elections; there are no autonomous election timers.
Details: [`m5.md`](../m5.md).

### M6 – Integration
`IntegratedDB` exposes transactions, ORM queries, snapshots and semantic search. Adapters make
M4 snapshots and the M5 cluster look like M3 tables. The demo uses warehouse, product, stock
and shipment tables. Details: [`m6.md`](../m6.md).

### Bonus – Vector search
MiniLM (384 dimensions) embeddings are written as segments at commit. An IVF index built with
k-means is compared against exact top-k. Details: [`vector.md`](../vector.md).

## 4. Experimental method

Each configuration uses seed 302, a warm-up and five measured runs. Raw CSV files are kept in
`benchmark_results/`. Correctness is asserted against expected values or a reference
implementation. Results come from different machines, so compare numbers only within a table.

| Results | Python / OS | Processor (Intel family 6) |
|---|---|---|
| M1, M2 | 3.14.1 / Windows 10 | model 142 |
| M3 join sample | 3.14.1 / Windows 10 | see `m3_status.json` |
| M4 | 3.14.8 / Windows 10 | model 158 |
| M5 | 3.12.10 / Windows 11 | model 140, 8 logical CPUs |
| TPC-H, M6 | 3.13.12 / Windows 11 | model 158, 12 logical CPUs |

## 5. Results

### 5.1 M1 – Storage

Buffer policies: 32 pages, 8 frames, 80% of requests to 4 hot pages.

| Policy | Hit ratio | Miss ratio | Disk reads | Mean access ms |
|---|---|---|---|---|
| LRU | 0.798 | 0.202 | 40.4 | 0.019 |
| FIFO | 0.703 | 0.297 | 59.4 | 0.021 |

LRU keeps the hot pages and needs about 32% fewer disk reads.

Layouts, 500 rows, 200 point reads:

| Metric | Row | Column |
|---|---|---|
| Average insert ms | 0.063 | 0.113 |
| Full scan ms | 10.30 | 23.86 |
| Projection scan ms | 8.89 | 17.49 |
| Average point read ms | 0.066 | 0.208 |
| File size bytes | 90,112 | 237,568 |

The row layout was faster in every measure here. At this size the column layout needs more
pages, including for the projection tested.

### 5.2 M2 – Indexing

500 initial rows, 200 operations; read-heavy is 90% reads, write-heavy 90% writes.

| Workload | Strategy | Lookup ms | Write path ms | Persisted ops/s | Build ms |
|---|---|---|---|---|---|
| Read-heavy | B+ tree | 0.083 | 0.059 | 2,901 | 5.4 |
| Read-heavy | LSM tree | 1.538 | 0.243 | 923 | 96.4 |
| Read-heavy | Full scan | 3.023 | 0.065 | 461 | – |
| Write-heavy | B+ tree | 0.140 | 0.086 | 2,384 | 7.1 |
| Write-heavy | LSM tree | 1.252 | 0.205 | 3,360 | 112.0 |
| Write-heavy | Full scan | 3.523 | 0.058 | 2,584 | – |

The B+ tree gives the fastest lookups. In the write-heavy case the LSM tree has the highest
persisted throughput because final persistence is much cheaper (about 8 ms against 69 ms).
The comparison is not like for like: B+ tree searches run in memory after loading a snapshot,
while the LSM tree can read SSTable pages. The initial persisted index size is 1,536,000 bytes
for the B+ tree and 12,288 bytes for the LSM tree.

### 5.3 M3 – Query processing

500 rows per table, 5,000 join result rows.

| Operation | Average ms |
|---|---|
| Hash join | 23.07 |
| Nested-loop join | 41.94 |
| Vectorized join | 42.74 |
| Optimizer's choice (hash) | 20.84 |
| Vectorized filter and projection | 11.00 |

The optimizer estimated a cost of 1,000 row operations for the hash join against 250,000 for
the nested loop and selected the hash join, which was also faster when measured.

TPC-H subset (scale 10: 1,500 customers, 15,000 orders, 60,000 line items), median ms. All
results matched a plain-Python reference.

| Query | Row layout | Column layout |
|---|---|---|
| Q1 | 877.9 | 1,871.2 |
| Q3 | 743.8 | 1,486.8 |
| Q6 | 523.5 | 1,458.2 |

### 5.4 M4 – Transactions and recovery

Concurrent increments of one row (all runs ended with the correct value):

| Isolation | Threads | Tx/s | Abort % | p95 ms |
|---|---|---|---|---|
| Read committed | 1 | 293.9 | 0.0 | 3.91 |
| Read committed | 4 | 204.5 | 0.0 | 49.27 |
| Repeatable read | 1 | 218.4 | 0.0 | 6.48 |
| Repeatable read | 4 | 108.6 | 54.1 | 16.87 |
| Serializable | 1 | 252.4 | 0.0 | 4.34 |
| Serializable | 4 | 131.0 | 42.0 | 14.35 |

Deadlocks: 8 of 8 induced cycles were detected in every run (mean 11.17 ms per cycle).

Recovery after a simulated crash, mean ms:

| Winner / loser updates | No checkpoint | With checkpoint |
|---|---|---|
| 40 / 4 | 52.4 | 35.8 |
| 160 / 16 | 65.4 | 62.7 |
| 320 / 32 | 95.2 | 102.2 |

All 30 recovery runs kept committed updates and undid unfinished ones. Checkpoints cut redo
work sharply, but the gain disappears at larger sizes because opening still parses the whole
log.

### 5.5 M5 – Distributed layer

96 vectors of 8 dimensions, one client, processes on one machine.

| Nodes / replicas | Write mean ms | Write p95 ms | Writes/s | Read ms | Vector ms | Failover ms |
|---|---|---|---|---|---|---|
| 1 / 1 | 15.7 | 18.5 | 63.6 | 0.39 | 0.37 | – |
| 3 / 2 | 57.1 | 133.8 | 19.9 | 1.07 | 1.15 | 39.5 |
| 5 / 3 | 83.9 | 115.5 | 12.0 | 2.18 | 2.26 | 94.7 |

Restart and catch-up took about 346 ms (3 nodes) and 338 ms (5 nodes). All 120 vector queries
matched an independent full scan. Adding nodes on one machine buys fault tolerance, not speed:
each write needs more messages and durable copies.

### 5.6 M6 – Integrated system

| Threads | Transactions/s | Retries in last run |
|---|---|---|
| 1 | 74.6 | 0 |
| 2 | 118.5 | 0 |
| 4 | 174.6 | 0 |
| 8 | 203.1 | 3 |

| Products | Matches | Index ms | Scan ms | Speed-up |
|---|---|---|---|---|
| 1,000 | 115 | 7.5 | 74.0 | 9.9× |
| 5,000 | 590 | 33.2 | 314.0 | 9.5× |
| 20,000 | 2,458 | 132.1 | 992.3 | 7.5× |

Reopening after a simulated crash took a median 738.5 ms at 1,000 rows, 2,746.1 ms at 5,000 and
8,369.4 ms at 20,000. In the 2,000-product demo, 99 transfers committed with total stock
unchanged, and the cluster table stayed readable after the leader was stopped.

### 5.7 Bonus – Vector search

Embedding ran at 239.5 texts/s on CPU. At 50,000 vectors, IVF with `nprobe=4` kept recall@10 at
1.00 and took 0.91 ms against 12.96 ms for exact search. Hybrid search at 10,000 rows took
8.6 ms, 67.1 ms and 294.7 ms per query at 1%, 10% and 50% selectivity, with recall@10 of 1.00.

## 6. Discussion

- **Write cost is dominated by M4.** In a 2,000-row load, `fsync` took 5.9 of 9.4 s: with one row
  per page, every dirty eviction from the full 64-frame pool syncs a page.
- **Throughput scales sub-linearly** (2.7× from 1 to 8 threads) because of row locks and a single
  WAL.
- **Indexes help most on selective filters**, since each match still costs a page read.
- **Recovery in the integrated system grows with table size** because derived indexes are rebuilt
  from a full scan.
- **The column layout did not pay off** on these queries, which read many columns. At TPC-H
  scale 1, Q6 was faster on the column layout (146 ms against 271 ms); we have not profiled why.
- **Hybrid search cost is mostly filtering**, not vector ranking.

### Problems met and lessons

- One hybrid-search measurement (2,211 ms) did not reproduce; alone it took about 410 ms, most
  likely because another benchmark was running. Benchmarks should run one at a time.
- Vector results recorded the model revision as unknown before the lookup was fixed; the model
  metadata should be checked before a long benchmark run.
- Automatic index selection originally wrote each key to only one index, so a key could be lost
  from view when the chosen index changed. Writing to every registered index and adding a
  regression test fixes it. The general lesson is to test across a policy switch.

## 7. Limitations and future work

- M4 tables and the M5 cluster are separate stores; no transaction spans both.
- No vacuum for old versions; a very busy row can fill its page.
- The optimizer chooses only between nested-loop and hash joins and does not cost scan choices.
- One-sided ranges scan instead of using the B+ tree.
- `IntegratedDB.query()` is not thread-safe.
- Vector segments are never deleted.
- TPC-H Q1 omits `sum_charge` (no arithmetic expressions in aggregates).
- Raft has no autonomous timers, log compaction or rebalancing, and ran on one host.

Future work: persist B+ tree snapshots, pack several rows per page, add group commit and fuzzy
checkpoints, read layouts through the buffer pool, and add scan costing.

## 8. Individual contributions

| Member | Parts |
|---|---|
| Mennatallah Aly | Disk manager, slotted pages, B+ tree, M3 query engine, M1 benchmark completion, layout and LSM additions |
| Karim Wael | Storage layouts and LSM tree, aggregation and TPC-H, M6 integration, vector bonus |
| Mariam Samir | Buffer pool, index manager, M4 transactions and recovery |
| Moamen Elsharkawy | Object store, M1/M2 benchmarks, M5 distributed layer |

## 9. Dependencies and references

Dependencies: NumPy, pytest, cryptography (encryption test), Matplotlib (charts),
sentence-transformers (bonus).

- Mohan et al., *ARIES: A Transaction Recovery Method*, ACM TODS, 1992.
- Ongaro and Ousterhout, *In Search of an Understandable Consensus Algorithm*, USENIX ATC, 2014.
- Comer, *The Ubiquitous B-Tree*, ACM Computing Surveys, 1979.
- O'Neil et al., *The Log-Structured Merge-Tree*, Acta Informatica, 1996.
- Jégou, Douze and Schmid, *Product Quantization for Nearest Neighbor Search*, IEEE TPAMI, 2011.
- Reimers and Gurevych, *Sentence-BERT*, EMNLP, 2019.
- TPC Benchmark H Standard Specification.

## Appendix – Reproducibility

```bash
pip install -r requirements.txt
python -m pytest -q
python -m benchmarks.bench_m1
python -m benchmarks.bench_m2
python -m benchmarks.bench_m3 --rows 500 --repeats 5
python -m benchmarks.tpch.bench_tpch --scale 10
python -m benchmarks.bench_m4
python -m benchmarks.bench_m5
python -m benchmarks.bench_m6
pip install -r requirements-semantic.txt
python -m benchmarks.bench_vector
python -m integration.demo
```

Raw measurements and configuration files are in `benchmark_results/`. The dataset generators are
`integration/domain.py` and `benchmarks/tpch/generate.py`.
