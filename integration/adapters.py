"""Expose M4 transaction snapshots to the M3 catalog, which reads any object with columns/len/scan."""

from query.memory_table import MemoryTable


class SnapshotTable(MemoryTable):
    """Rows visible to `tx`, as (row_id, *values); `row_ids` limits the read to those rows."""

    def __init__(self, tx, table: str, row_ids=None):
        if row_ids is None:
            pairs = tx.scan(table)
        else:
            pairs = [(row_id, tx.get(table, row_id)) for row_id in sorted(set(row_ids))]
        super().__init__(("row_id",) + tuple(tx.db.table_columns(table)),
                         [(row_id,) + values for row_id, values in pairs if values is not None])


class ClusterTable(MemoryTable):
    """Current rows of an M5 cluster (read through its Raft leader) as (key, value)."""

    def __init__(self, cluster):
        super().__init__(("key", "value"), [(record.key, record.value) for record in cluster.scan()])
