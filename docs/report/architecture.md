# Architecture

```mermaid
flowchart TB
    user["Application / demo<br/>integration.demo"]

    subgraph M6["M6 · integration/"]
        idb["IntegratedDB<br/>transaction() · query() · snapshot() · semantic()"]
        adapters["SnapshotTable · ClusterTable<br/>(adapters.py)"]
        vcols["VectorColumns<br/>(vectors.py)"]
    end

    subgraph M3["M3 · query/"]
        orm["ORM / QuerySet<br/>filter · select · group_by · order_by · limit"]
        engine["QueryEngine<br/>vectorized select · joins · aggregate"]
        opt["QueryOptimizer + QueryPlan"]
        catalog["Catalog"]
    end

    subgraph M2["M2 · indexes/ + storage/object_store.py"]
        im["IndexManager"]
        bpt["B+ Tree"]
        lsm["LSM Tree"]
        obj["ObjectStore"]
    end

    subgraph M4["M4 · transactions/"]
        db["Database<br/>MVCC · strict 2PL · deadlock detection"]
        wal["WAL + ARIES recovery"]
    end

    subgraph M1["M1 · storage/"]
        bp["BufferPoolManager (LRU/FIFO)"]
        dm["DiskManager + SlottedPage"]
    end

    subgraph M5["M5 · distributed/"]
        cluster["Cluster: Raft peers (processes)<br/>BLAKE2b shards · replicas"]
    end

    subgraph BONUS["Bonus · vector/"]
        embed["MiniLMEmbedder<br/>all-MiniLM-L6-v2, 384-d"]
        ivf["IVFIndex (k-means + inverted lists)"]
        exact["exact_top_k"]
        seg["SegmentStore"]
    end

    user --> idb
    idb --> orm --> engine --> catalog
    engine --> opt
    catalog --> adapters
    adapters --> db
    adapters --> cluster
    idb -->|"after commit"| im --> bpt
    im -.-> lsm
    idb --> vcols
    vcols --> embed
    vcols --> ivf
    vcols --> exact
    vcols --> seg --> obj
    db --> wal
    db --> bp --> dm
    wal --> dm
    obj --> dm
```

Data flow of one write: `IntegratedDB.transaction()` → M4 `Transaction.insert/update/delete`
(WAL record, page in the buffer pool) → before commit, pending texts are embedded and written
as one ObjectStore segment, and the rows' `vec_segment` is set inside the same transaction →
commit (WAL force) → after commit, the B+ tree and IVF indexes are updated.

Data flow of one read: `idb.query(t).filter(...)` → if an indexed column has an `==` or a
two-sided range filter, the B+ tree returns row ids → `SnapshotTable` reads those rows (or all
rows) from a REPEATABLE READ snapshot → the M3 engine runs the vectorized filter, projection,
aggregation and plan.

Recovery: `Database` runs ARIES (analysis, redo, undo) on open. `IntegratedDB` then rebuilds the
B+ trees from a table scan. It loads the IVF snapshot if the fingerprint of the (row_id,
vec_segment) pairs matches; otherwise it rebuilds the index from the segments.
