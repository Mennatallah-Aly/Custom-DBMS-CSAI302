"""A small ORM-style query interface for the custom DBMS."""

from query.engine import QueryEngine


class QuerySet:
    """Build and execute safe structured queries for one table."""

    ALLOWED_OPERATORS = {"==", "!=", "<", "<=", ">", ">="}

    def __init__(self, engine: QueryEngine, table_name: str):
        self.engine = engine
        self.table_name = table_name
        self.selected_columns = None
        self.conditions = []
        self.group_columns = []
        self.ordering = []
        self.row_limit = None

        self.engine.catalog.get_table(table_name)

    def select(self, *columns: str):
        """Choose the columns returned by the query."""
        table = self.engine.catalog.get_table(self.table_name)

        if not columns:
            raise ValueError("At least one column must be selected")

        for column in columns:
            if column not in table.columns:
                raise ValueError(f"Unknown column: {column}")

        self.selected_columns = list(columns)
        return self

    def filter(self, column: str, operator: str, value):
        """Add a validated comparison condition."""
        table = self.engine.catalog.get_table(self.table_name)

        if column not in table.columns:
            raise ValueError(f"Unknown column: {column}")

        if not isinstance(operator, str) or operator not in self.ALLOWED_OPERATORS:
            raise ValueError(f"Unsupported operator: {operator}")

        self.conditions.append((column, operator, value))
        return self

    def _execute(self, run):
        """Every terminal method runs through here; subclasses can prepare the table first."""
        return run()

    def sum_product(self, left_column: str, right_column: str):
        """Return SUM(left_column * right_column) for filtered rows."""
        return self._execute(lambda: self.engine.sum_product(
            self.table_name,
            left_column,
            right_column,
            filter_conditions=self.conditions,
        ))

    def group_by(self, *columns: str):
        """Group rows by these columns before aggregate()."""
        table = self.engine.catalog.get_table(self.table_name)
        for column in columns:
            if column not in table.columns:
                raise ValueError(f"Unknown column: {column}")
        self.group_columns = list(columns)
        return self

    def order_by(self, *columns: str):
        """Sort results by output columns or aggregate aliases; prefix '-' for descending."""
        self.ordering = list(columns)
        return self

    def limit(self, count: int):
        if type(count) is not int or count < 0:
            raise ValueError("limit must be a non-negative integer")
        self.row_limit = count
        return self

    def aggregate(self, *specs: tuple[str, str, str]) -> list[tuple]:
        """Run GROUP BY with (func, column, alias) specs, e.g. ("sum", "qty", "total")."""
        rows = self._execute(lambda: self.engine.aggregate(
            self.table_name, self.group_columns, list(specs), filter_conditions=self.conditions
        ))
        return self._finish(rows, self.group_columns + [alias for _, _, alias in specs])

    def all(self) -> list[tuple]:
        """Execute the query through the custom query engine."""
        rows = self._execute(lambda: self.engine.select(
            self.table_name,
            columns=self.selected_columns,
            filter_conditions=self.conditions,
        ))
        names = self.selected_columns or list(self.engine.catalog.get_table(self.table_name).columns)
        return self._finish(rows, names)

    def _finish(self, rows: list[tuple], names: list[str]) -> list[tuple]:
        for key in reversed(self.ordering):  # stable sorts, last key first
            column = key.lstrip("-")
            if column not in names:
                raise ValueError(f"Unknown order_by column: {column}")
            index = names.index(column)
            rows = sorted(rows, key=lambda row: row[index], reverse=key.startswith("-"))
        return rows if self.row_limit is None else rows[:self.row_limit]


class ORM:
    """ORM entry point connected to the custom query engine."""

    def __init__(self, engine: QueryEngine):
        self.engine = engine

    def table(self, table_name: str) -> QuerySet:
        """Return a query builder for a registered table."""
        return QuerySet(self.engine, table_name)
