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

    def sum_product(self, left_column: str, right_column: str):
        """Return SUM(left_column * right_column) for filtered rows."""
        return self.engine.sum_product(
            self.table_name,
            left_column,
            right_column,
            filter_conditions=self.conditions,
        )

    def all(self) -> list[tuple]:
        """Execute the query through the custom query engine."""
        return self.engine.select(
            self.table_name,
            columns=self.selected_columns,
            filter_conditions=self.conditions,
        )


class ORM:
    """ORM entry point connected to the custom query engine."""

    def __init__(self, engine: QueryEngine):
        self.engine = engine

    def table(self, table_name: str) -> QuerySet:
        """Return a query builder for a registered table."""
        return QuerySet(self.engine, table_name)
