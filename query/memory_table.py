"""In-memory table so intermediate results (joins, adapters) can feed the query engine."""


class MemoryTable:
    def __init__(self, columns, rows):
        self.columns = tuple(columns)
        self.rows = [tuple(row) for row in rows]

    def __len__(self) -> int:
        return len(self.rows)

    def scan(self, columns=None):
        if columns is None:
            return iter(self.rows)
        positions = [self.columns.index(column) for column in columns]
        return (tuple(row[p] for p in positions) for row in self.rows)
