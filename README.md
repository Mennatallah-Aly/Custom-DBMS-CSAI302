# Custom-DBMS-CSAI302
Custom Database Management System – CSAI 302 Course Project, Fall 2026

## Milestone 5 - Distributed Layer

M5 uses independently persisted Raft peers and the M4 transaction engine for
shard materialization. It supports replicated shards, atomic cross-shard write
batches, failover with catch-up, and exact Euclidean or cosine top-k search.

```text
python -m distributed.demo
python -m unittest discover -s tests -p test_m5_distributed.py -v
python -m benchmarks.bench_m5
```

See [M5 design and reproduction](docs/m5.md) for the API, process failure
model, correctness checks and measured results.

## Milestone 4 - Transaction and Recovery System

M4 adds MVCC transactions with four isolation levels, strict two-phase row
locking with deadlock detection, a checksummed write-ahead log and ARIES
redo/undo recovery (including checkpoints and simulated crashes). It reuses
the team's `storage.disk_manager.DiskManager` and
`storage.buffer_pool.BufferPoolManager`; M1/M2 modules are unchanged.

```python
from transactions import Database, IsolationLevel

db = Database("data/mydb")  # default SERIALIZABLE
db.create_table("accounts", ["id", "name", "balance"])
with db.transaction(IsolationLevel.READ_COMMITTED) as tx:
    row_id = tx.insert("accounts", (1, "Alice", 100))
    tx.update("accounts", row_id, {"balance": 90})
    print(tx.get("accounts", row_id))
```

- `transactions/engine.py`: `Database`, `Transaction`, MVCC visibility, commit/abort, ARIES recovery
- `transactions/isolation.py`: READ UNCOMMITTED / READ COMMITTED / REPEATABLE READ / SERIALIZABLE
- `transactions/lock_manager.py`: S/X locks, upgrades, wait-for graph, youngest-victim deadlock detection
- `transactions/wal.py` + `transactions/storage.py`: WAL records with CRC32, torn-tail repair, `WALDisk` WAL-rule adapter
- `transactions/page.py`: row version-chain page with page-LSN header
- `tests/test_m4_*.py`: 25 tests for MVCC/isolation, locks/deadlocks and recovery
- `benchmarks/bench_m4.py`: reproducible concurrency, deadlock and recovery benchmarks
- `docs/m4.md`: design, isolation behavior, ARIES phases, results, limitations and integration notes
- `benchmark_results/m4/`: raw/summary CSVs, `m4_status.json` and SVG/PNG plots

Run from the repository root:

```powershell
python -m unittest discover -s tests -v
python -m benchmarks.bench_m4
```

See `docs/m4.md` for test evidence, measured results and the crash model.

## Member 4 · persistence, object storage and benchmarks

Use `ObjectStore(directory).put(blob)` for large byte strings. Store the returned
object ID in a regular table field and pass it to `get(object_id)` after reopening.
Each immutable object occupies its own file of checksummed 4096-byte slotted pages.
The header records the plaintext and stored lengths. Publication occurs after all
chunks are written. The current API processes one complete blob in memory.

```python
from storage.object_store import ObjectStore

objects = ObjectStore("documents")
document_id = objects.put(b"example document")
assert objects.get(document_id) == b"example document"
```

An optional pair of byte-to-byte callbacks, `encrypt=` and `decrypt=`, protects
the payload before writing and restores it after reading. The caller supplies the
encryption scheme and keys. The object ID and header lengths remain visible.
The AES-GCM integration test uses an ephemeral key and requires `cryptography`.

These Member 4 modules rely on the team's storage.layouts, indexes.lsm_tree, and storage.buffer_pool components. Merge or check out the other members' work before running the integrated tests and benchmarks.

Run the tests and reproduce both sets of measurements from the repository root.
The replacement-policy experiment uses Member 3's `storage/buffer_pool.py`.

```powershell
python -m unittest discover -s tests -v
python -m benchmarks.bench_m1
python -m benchmarks.bench_m2
```

The scripts write raw per-run CSVs, summaries, environment and workload settings,
and plots under `benchmark_results/m1` and `benchmark_results/m2` by default. Sample outputs checked into this branch are under `benchmarks/benchmark_results/`. Both use
seed 302, warm-up, and five measured repetitions per configuration by default.
The M1 policy test compares identical page sequences on eight frames. Its hit/miss
ratios describe the DBMS buffer pool. Page I/O timings measure calls to DiskManager
and include effects of the operating system's file cache.

M2 starts with 500 rows and replays 200 operations, with either 90% reads or
90% writes. Indexed lookup timing includes fetching the matching row. The B+
Tree searches a reloaded snapshot in memory, while the LSM can read SSTable
pages. The CSV records foreground operations and persistence costs separately.

## Member 1 / M3 - Query Processing Engine

The M3 query-processing layer is implemented in `query/` and integrates with
the existing RowLayout and ColumnLayout storage implementations.

### Features

- **Catalog:** Registers tables and exposes their storage metadata.
- **ORM API:** Provides table selection, structured filtering, and aggregation.
- **Query Engine:** Executes filtering, projection, joins, and aggregation.
- **Vectorized Operations:** Uses NumPy-based batch filtering and projection,
  plus batched vectorized join comparisons.
- **Join Algorithms:** Supports nested-loop, hash, and vectorized joins.
- **Cost-Based Optimizer:** Estimates nested-loop and hash join costs and
  selects the lower estimated-cost algorithm for automatic joins.
- **Query Plans:** Exposes the most recent execution plan through `explain()`.
- **Aggregation:** Supports `SUM(column_a * column_b)` through `sum_product()`.

The ORM accepts structured filter conditions rather than raw SQL strings.
The current implementation does not provide a general-purpose SQL parser.

### Running M3 Tests

Run all project tests from the repository root:

```powershell
python -m pytest -q
```

### Running the M3 Benchmark

```powershell
python -m benchmarks.bench_m3 --rows 500 --repeats 5
```

The benchmark writes raw measurements, summary statistics, execution plans,
and status metadata to `benchmarks/benchmark_results/m3/`.

The checked-in sample benchmark uses 500 rows per table and five measured
repetitions. It uses deterministic synthetic data, not an official TPC-H dataset.
JOIN timings include result materialization, and SELECT timings include
filtering and projection.

### Sample Benchmark Results

| Operation | Algorithm | Average time (ms) |
|---|---|---:|
| JOIN | Auto | 20.84 |
| JOIN | Hash | 23.07 |
| JOIN | Nested Loop | 41.94 |
| JOIN | Vectorized | 42.74 |
| SELECT + Filter + Project | Vectorized Filter | 11.00 |

The optimizer selected the hash join algorithm in this sample run.
All SELECT and JOIN correctness checks passed.

### TPC-H Q6 Correctness Test

`tests/m3/test_tpch_q6.py` checks the Q6 filtering and aggregation semantics
using a small synthetic lineitem-like dataset. It tests date boundaries,
discount bounds, quantity filtering, and
`SUM(extendedprice * discount)` with both RowLayout and ColumnLayout.

This is a correctness test using synthetic data, not a benchmark on the
official TPC-H dataset.
