
"""Table catalog for the custom DBMS query engine."""

from dataclasses import dataclass
from typing import Any


@dataclass
class TableMetadata:
    """Metadata describing a registered table."""

    name: str
    storage: Any
    columns: tuple[str, ...]

    @property
    def row_count(self) -> int:
        return len(self.storage)


class Catalog:
    """Registry of tables available to the query engine."""

    def __init__(self) -> None:
        self._tables: dict[str, TableMetadata] = {}

    def register_table(self, name: str, storage: Any) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Table name must be a non-empty string")

        if name in self._tables:
            raise ValueError(f"Table '{name}' is already registered")

        columns = getattr(storage, "columns", None)

        if not columns:
            raise ValueError("Storage must expose a non-empty columns schema")

        self._tables[name] = TableMetadata(
            name=name,
            storage=storage,
            columns=tuple(columns),
        )

    def get_table(self, name: str) -> TableMetadata:
        try:
            return self._tables[name]
        except KeyError:
            raise KeyError(f"Table '{name}' is not registered") from None

    def unregister_table(self, name: str) -> None:
        if name not in self._tables:
            raise KeyError(f"Table '{name}' is not registered")

        del self._tables[name]

    def list_tables(self) -> list[str]:
        return sorted(self._tables)

    def has_table(self, name: str) -> bool:
        return name in self._tables
