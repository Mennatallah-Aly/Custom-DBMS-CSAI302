"""IntegratedDB: M4 tables (on M1 storage) queried through M3, with M2 indexes kept after commit.

Indexes are derived data: they change only after a successful commit and are rebuilt
from the recovered tables whenever the database opens.
"""

import json
import threading
from contextlib import contextmanager
from pathlib import Path

from indexes.bplus_tree import BPlusTree
from indexes.index_manager import IndexManager
from integration.adapters import ClusterTable, SnapshotTable
from integration.vectors import SEGMENT_COLUMN, VectorColumns
from query.catalog import Catalog
from query.engine import QueryEngine
from query.memory_table import MemoryTable
from query.orm import QuerySet
from transactions import Database
from vector.exact import exact_top_k

READ_ISOLATION = "REPEATABLE READ"
CLUSTER_TABLE = "cluster"  # catalog name of the M5 cluster's rows
_RANGE_OPS = {">", ">=", "<", "<="}


class IntegratedTx:
    """An M4 transaction that also records which index entries change."""

    def __init__(self, idb: "IntegratedDB", tx):
        self._idb, self.tx, self.deltas = idb, tx, []
        self.pending_texts: dict[str, dict[int, str]] = {}  # rows whose vector must be (re)computed
        self.vector_removes: list[tuple[str, int]] = []

    def _text_position(self, table: str):
        return self._idb.vectors.text_position(table, self._idb.db.table_columns(table))

    def insert(self, table: str, values) -> int:
        values = tuple(values)
        position = self._text_position(table)
        if position is not None:
            values += (None,)  # vec_segment is filled at commit
        row_id = self.tx.insert(table, values)
        self.deltas.append(("add", table, row_id, values))
        if position is not None:
            self.pending_texts.setdefault(table, {})[row_id] = values[position]
        return row_id

    def update(self, table: str, row_id: int, new_values) -> bool:
        old = self.tx.get(table, row_id)
        position = self._text_position(table)
        if position is not None and old is not None and not isinstance(new_values, dict):
            new_values = tuple(new_values) + (old[-1],)
        changed = self.tx.update(table, row_id, new_values)
        if changed and old is not None:
            new = self.tx.get(table, row_id)
            self.deltas += [("remove", table, row_id, old), ("add", table, row_id, new)]
            if position is not None and new[position] != old[position]:
                self.pending_texts.setdefault(table, {})[row_id] = new[position]
        return changed

    def delete(self, table: str, row_id: int) -> bool:
        old = self.tx.get(table, row_id)
        deleted = self.tx.delete(table, row_id)
        if deleted and old is not None:
            self.deltas.append(("remove", table, row_id, old))
            if self._text_position(table) is not None:
                self.pending_texts.get(table, {}).pop(row_id, None)
                self.vector_removes.append((table, row_id))
        return deleted

    def get(self, table: str, row_id: int):
        return self.tx.get(table, row_id)

    def scan(self, table: str, predicate=None):
        return self.tx.scan(table, predicate)


def _key(value):
    """B+ tree key that orders NULLs, numbers and strings without comparing across types."""
    return (value is None, isinstance(value, str), value)


class IndexedQuerySet(QuerySet):
    """ORM query that reads a fresh committed snapshot, using an index when a filter allows it."""

    def __init__(self, idb: "IntegratedDB", table_name: str):
        self.idb = idb
        super().__init__(idb.engine, table_name)

    def _row_ids(self):
        for column in self.idb.indexed_columns(self.table_name):
            index = self.idb.indexes[(self.table_name, column)]
            equal = [v for c, op, v in self.conditions if c == column and op == "=="]
            if equal:
                return column, index.search(_key(equal[0]))[0] or []
            lows = [v for c, op, v in self.conditions if c == column and op in (">", ">=")]
            highs = [v for c, op, v in self.conditions if c == column and op in ("<", "<=")]
            if lows and highs:
                found, _ = index.range_search(_key(max(lows)), _key(min(highs)))
                return column, [row_id for _, ids in found for row_id in ids]
        return None, None

    def _execute(self, run):
        tx = self.idb.db.begin(READ_ISOLATION)
        try:
            column, row_ids = self._row_ids()
            self.idb._register(self.table_name, self.idb._fresh(tx, self.table_name, row_ids))
            self.idb.last_index = f"{self.table_name}.{column}" if column else None
            return run()
        finally:
            tx.commit()


class IntegratedDB:
    def __init__(self, path, cluster=None, embedder=None):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self._meta_path = self.path / "integration.json"
        self.meta = json.loads(self._meta_path.read_text()) if self._meta_path.exists() else {"indexes": {}}
        self.db = Database(self.path / "tables")
        self.catalog = Catalog()
        self.engine = QueryEngine(self.catalog)
        self.cluster = cluster
        self.last_index = None
        self._derived_lock = threading.Lock()  # index/vector read-modify-write after concurrent commits
        self.indexes: dict[tuple[str, str], IndexManager] = {}
        self.vectors = VectorColumns(self.meta, self.path / "vectors")
        self._embedder = None
        if embedder is not None:
            self.vectors.check_model(embedder.manifest)
            self._embedder = embedder
        for table in self.db.list_tables():
            self._register(table, MemoryTable(("row_id",) + self.db.table_columns(table), []))
        if cluster is not None:
            self._register(CLUSTER_TABLE, MemoryTable(("key", "value"), []))
        self._rebuild_indexes()

    @property
    def embedder(self):
        if self._embedder is None:
            from vector.embed import MiniLMEmbedder
            embedder = MiniLMEmbedder()
            self.vectors.check_model(embedder.manifest)
            self._embedder = embedder
        return self._embedder

    @property
    def vector_source(self) -> dict[str, str]:
        """Per vector table: "snapshot" or "rebuild" (how the IVF index was restored on open), or "new"."""
        return self.vectors.source

    # -- schema ------------------------------------------------------------
    def create_table(self, name: str, columns, index_on=(), embed_column: str | None = None) -> None:
        """`embed_column` adds semantic search over that text column (stored column `vec_segment`)."""
        unknown = set(index_on) - set(columns)
        if unknown:
            raise ValueError(f"Cannot index unknown columns: {sorted(unknown)}")
        if embed_column is not None and embed_column not in columns:
            raise ValueError(f"Cannot embed unknown column: {embed_column}")
        columns = tuple(columns) + ((SEGMENT_COLUMN,) if embed_column else ())
        manifest = self.embedder.manifest if embed_column else None
        self.db.create_table(name, columns)
        self.meta["indexes"][name] = list(index_on)
        if embed_column:
            self.vectors.register(name, embed_column, manifest)
        self._save_meta()
        self._register(name, MemoryTable(("row_id",) + columns, []))
        for column in index_on:
            self.indexes[(name, column)] = self._new_index()

    def indexed_columns(self, table: str) -> list[str]:
        return self.meta["indexes"].get(table, [])

    # -- transactions --------------------------------------------------------
    @contextmanager
    def transaction(self, isolation=None):
        itx = IntegratedTx(self, self.db.begin(isolation))
        try:
            yield itx
            vector_adds = self.vectors.flush(itx.tx, itx.pending_texts, lambda: self.embedder)
        except BaseException:
            if itx.tx.state == "ACTIVE":
                itx.tx.rollback()
            raise
        with self._derived_lock:  # commit inside the lock so derived state applies in commit order
            itx.tx.commit()
            self._apply(itx.deltas)
            self.vectors.apply(vector_adds, itx.vector_removes)

    # -- queries -------------------------------------------------------------
    def query(self, table: str) -> IndexedQuerySet:
        return IndexedQuerySet(self, table)

    @contextmanager
    def snapshot(self, *tables: str):
        """Register committed snapshots of `tables` so engine.join and friends can read them."""
        tx = self.db.begin(READ_ISOLATION)
        try:
            for table in tables:
                self._register(table, self._fresh(tx, table))
            yield self.engine
        finally:
            tx.commit()

    def semantic(self, table: str, text: str, k: int, filters=()) -> list[tuple[tuple, float]]:
        """Hybrid search: structured `filters` (ORM conditions) first, then rank by similarity to `text`.

        Few matches are ranked exactly; many go through IVF restricted to the matches, widening
        nprobe until k hits are found or every list was probed.
        """
        if table not in self.vectors.indexes:
            raise ValueError(f"{table} has no embedded column")
        index = self.vectors.indexes[table]
        query = self.embedder.embed([text])[0]
        if filters:
            matches = self.filtered_ids(table, filters)
            if len(matches) <= max(10 * k, 200):
                ids, matrix = index.get_vectors(matches)
                hits = exact_top_k(matrix, ids, query, k)
            else:
                allowed, nprobe = set(matches), index.nprobe
                while True:
                    hits = index.search(query, k, nprobe=nprobe, allowed=allowed)
                    if len(hits) >= k or nprobe >= len(index.centroids):
                        break
                    nprobe *= 2
        else:
            hits = index.search(query, k)
        tx = self.db.begin(READ_ISOLATION)
        try:
            rows = {row[0]: row for row in SnapshotTable(tx, table, [i for i, _ in hits]).scan()}
        finally:
            tx.commit()
        return [(rows[row_id], score) for row_id, score in hits if row_id in rows]

    def filtered_ids(self, table: str, filters) -> list[int]:
        """Row ids matching ORM `filters` [(column, op, value), ...], through the index when possible."""
        queryset = self.query(table).select("row_id")
        for column, operator, value in filters:
            queryset.filter(column, operator, value)
        return [row_id for (row_id,) in queryset.all()]

    def save_vector_snapshot(self) -> None:
        """Persist every IVF index so the next open can skip the rebuild (if rows are unchanged)."""
        with self._derived_lock:  # the snapshot must match the in-memory index exactly
            tx = self.db.begin(READ_ISOLATION)
            try:
                self.vectors.save_snapshot(tx)
            finally:
                tx.commit()
        self._save_meta()

    def explain(self) -> str:
        plan = self.engine.explain()
        return f"IndexLookup({self.last_index})\n{plan}" if self.last_index else plan

    def close(self) -> None:
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -- internals -----------------------------------------------------------
    @staticmethod
    def _new_index() -> IndexManager:
        return IndexManager(bplus_index=BPlusTree(max_keys=64), preferred_index="bplus")

    def _fresh(self, tx, table: str, row_ids=None):
        if table == CLUSTER_TABLE and self.cluster is not None:
            return ClusterTable(self.cluster)
        return SnapshotTable(tx, table, row_ids)

    def _register(self, name: str, storage) -> None:
        if self.catalog.has_table(name):
            self.catalog.unregister_table(name)
        self.catalog.register_table(name, storage)

    def _save_meta(self) -> None:
        self._meta_path.write_text(json.dumps(self.meta, indent=2))

    def _apply(self, deltas) -> None:
        """Fold deltas into one read-modify-write per (index, key)."""
        changes: dict[tuple, list] = {}
        positions: dict[str, list] = {}
        for action, table, row_id, values in deltas:
            if table not in positions:
                columns = self.db.table_columns(table)
                positions[table] = [(c, columns.index(c)) for c in self.indexed_columns(table)]
            for column, position in positions[table]:
                changes.setdefault((table, column, _key(values[position])), []).append((action, row_id))
        for (table, column, key), steps in changes.items():
            index = self.indexes[(table, column)]
            ids = list(index.search(key)[0] or [])
            for action, row_id in steps:
                if action == "add":
                    ids.append(row_id)
                elif row_id in ids:
                    ids.remove(row_id)
            index.insert(key, ids)

    def _rebuild_indexes(self) -> None:
        tx = self.db.begin(READ_ISOLATION)
        try:
            for table, columns in self.meta["indexes"].items():
                if not columns:
                    continue
                for column in columns:
                    self.indexes[(table, column)] = self._new_index()
                self._apply([("add", table, row_id, values) for row_id, values in tx.scan(table)])
            self.vectors.open(tx)
        finally:
            tx.commit()
