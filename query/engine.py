"""Query execution engine for the custom DBMS."""

from itertools import islice

from query.catalog import Catalog
from query.optimizer import QueryOptimizer
from query.plan import QueryPlan
from query.operators import (
    vectorized_select,
    vectorized_filter,
    vectorized_project,
    vectorized_sum_product,
    nested_loop_join,
    hash_join,
    vectorized_join,
)


class QueryEngine:
    """Executes structured SELECT and JOIN operations."""

    def __init__(self, catalog: Catalog):
        self.catalog = catalog
        self.optimizer = QueryOptimizer()
        self.last_join_plan = None
        self.last_query_plan = None

    def explain(self) -> str:
        """Return the visualization of the most recent query plan."""
        if self.last_query_plan is None:
            raise RuntimeError("No query has been executed yet")

        return self.last_query_plan.visualize()

    def select(
        self,
        table_name: str,
        columns: list[str] | None = None,
        where: dict | None = None,
        batch_size: int = 1024,
        filter_conditions: list[tuple[str, str, object]] | None = None,
    ) -> list[tuple]:

        table = self.catalog.get_table(table_name)
        schema = table.columns

        selected_columns = (
            list(schema) if columns is None else list(columns)
        )

        for column in selected_columns:
            if column not in schema:
                raise ValueError(f"Unknown column: {column}")

        conditions = {} if where is None else where

        if not isinstance(conditions, dict):
            raise TypeError("where must be a dictionary")

        for column in conditions:
            if column not in schema:
                raise ValueError(f"Unknown column in WHERE: {column}")

        if filter_conditions is None:
            filter_conditions = []

        if not isinstance(filter_conditions, (list, tuple)):
            raise TypeError("filter_conditions must be a list or tuple")

        allowed_operators = {"==", "!=", "<", "<=", ">", ">="}
        normalized_filters = []

        for condition in filter_conditions:
            if not isinstance(condition, (list, tuple)) or len(condition) != 3:
                raise ValueError(
                    "Each filter condition must contain "
                    "(column, operator, value)"
                )

            column, operator, value = condition

            if column not in schema:
                raise ValueError(f"Unknown column in filter: {column}")

            if operator not in allowed_operators:
                raise ValueError(f"Unsupported operator: {operator}")

            normalized_filters.append((column, operator, value))

        row_count = table.row_count

        scan_plan = QueryPlan(
            operation="TableScan",
            table=table_name,
            details="Read required columns",
            estimated_cost=row_count,
        )

        current_plan = scan_plan

        if conditions or normalized_filters:
            filter_details = [
                f"{column} == {value}"
                for column, value in conditions.items()
            ]
            filter_details.extend(
                f"{column} {operator} {value}"
                for column, operator, value in normalized_filters
            )

            current_plan = QueryPlan(
                operation="Filter",
                details=" AND ".join(filter_details),
                estimated_cost=row_count,
                children=(current_plan,),
            )

        if selected_columns != list(schema):
            current_plan = QueryPlan(
                operation="Project",
                details=", ".join(selected_columns),
                estimated_cost=row_count,
                children=(current_plan,),
            )

        self.last_query_plan = current_plan

        filter_columns = [
            column for column, _, _ in normalized_filters
        ]

        required_columns = list(dict.fromkeys(
            selected_columns
            + list(conditions.keys())
            + filter_columns
        ))

        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")

        required_positions = {
            column: index
            for index, column in enumerate(required_columns)
        }

        projection_indices = [
            required_positions[column]
            for column in selected_columns
        ]

        results = []
        scan = iter(table.storage.scan(columns=required_columns))

        while True:
            rows = list(islice(scan, batch_size))
            if not rows:
                break

            for column, value in conditions.items():
                position = required_positions[column]
                rows = vectorized_filter(
                    rows,
                    conditions={position: value},
                    batch_size=batch_size,
                )

            for column, operator, value in normalized_filters:
                position = required_positions[column]
                rows = vectorized_filter(
                    rows,
                    conditions={position: value},
                    operators={position: operator},
                    batch_size=batch_size,
                )

            if not selected_columns:
                results.extend([tuple() for _ in rows])
            else:
                results.extend(
                    vectorized_project(rows, projection_indices)
                )

        return results

    def sum_product(
        self,
        table_name: str,
        left_column: str,
        right_column: str,
        filter_conditions: list[tuple[str, str, object]] | None = None,
        batch_size: int = 1024,
    ):
        """Calculate SUM(left_column * right_column) after filtering."""
        table = self.catalog.get_table(table_name)
        schema = table.columns

        for column in (left_column, right_column):
            if column not in schema:
                raise ValueError(f"Unknown column: {column}")

        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")

        if filter_conditions is None:
            filter_conditions = []

        if not isinstance(filter_conditions, (list, tuple)):
            raise TypeError("filter_conditions must be a list or tuple")

        allowed_operators = {"==", "!=", "<", "<=", ">", ">="}
        normalized_filters = []

        for condition in filter_conditions:
            if not isinstance(condition, (list, tuple)) or len(condition) != 3:
                raise ValueError(
                    "Each filter condition must contain "
                    "(column, operator, value)"
                )

            column, operator, value = condition

            if column not in schema:
                raise ValueError(f"Unknown column in filter: {column}")

            if operator not in allowed_operators:
                raise ValueError(f"Unsupported operator: {operator}")

            normalized_filters.append((column, operator, value))

        required_columns = list(dict.fromkeys(
            [left_column, right_column]
            + [column for column, _, _ in normalized_filters]
        ))

        positions = {
            column: index
            for index, column in enumerate(required_columns)
        }

        self.last_query_plan = QueryPlan(
            operation="Aggregate",
            table=table_name,
            details=f"SUM({left_column} * {right_column})",
            estimated_cost=table.row_count,
            children=(
                QueryPlan(
                    operation="Filter" if normalized_filters else "TableScan",
                    details=" AND ".join(
                        f"{column} {operator} {value}"
                        for column, operator, value in normalized_filters
                    ),
                    estimated_cost=table.row_count,
                ),
            ),
        )

        total = 0
        scan = iter(table.storage.scan(columns=required_columns))

        while True:
            rows = list(islice(scan, batch_size))
            if not rows:
                break

            for column, operator, value in normalized_filters:
                position = positions[column]
                rows = vectorized_filter(
                    rows,
                    conditions={position: value},
                    operators={position: operator},
                    batch_size=batch_size,
                )

            if rows:
                total += vectorized_sum_product(
                    rows,
                    positions[left_column],
                    positions[right_column],
                    batch_size=batch_size,
                )

        return total

    AGGREGATES = {"sum", "count", "avg", "min", "max", "sum_product"}

    def aggregate(
        self,
        table_name: str,
        group_by: list[str],
        aggregates: list[tuple[str, str, str]],
        filter_conditions: list[tuple[str, str, object]] | None = None,
    ) -> list[tuple]:
        """GROUP BY group_by with (func, column, alias) aggregates, sorted by group."""
        schema = self.catalog.get_table(table_name).columns
        if not aggregates:
            raise ValueError("At least one aggregate is required")
        inputs = []  # each aggregate's input columns as a tuple
        for func, column, _alias in aggregates:
            if func not in self.AGGREGATES:
                raise ValueError(f"Unsupported aggregate: {func}")
            if func == "sum_product" and (not isinstance(column, tuple) or len(column) != 2):
                raise ValueError("sum_product takes a (left, right) column pair")
            names = column if func == "sum_product" else (column,)
            for name in names:
                if name not in schema and not (name == "*" and func == "count"):
                    raise ValueError(f"Unknown aggregate column: {name}")
            inputs.append(tuple(name for name in names if name != "*"))
        value_columns = [name for names in inputs for name in names]
        columns = list(dict.fromkeys(list(group_by) + value_columns))
        rows = self.select(table_name, columns=columns, filter_conditions=filter_conditions)
        position = {column: index for index, column in enumerate(columns)}
        groups: dict[tuple, list[tuple]] = {}
        for row in rows:
            groups.setdefault(tuple(row[position[c]] for c in group_by), []).append(row)

        def compute(func, column, members):
            if func == "count":
                return len(members)
            if func == "sum_product":
                left, right = (position[name] for name in column)
                return sum(row[left] * row[right] for row in members)
            values = [row[position[column]] for row in members]
            if func == "sum":
                return sum(values)
            if func == "avg":
                return sum(values) / len(values)
            return min(values) if func == "min" else max(values)

        self.last_query_plan = QueryPlan(
            operation="Aggregate",
            details=f"GROUP BY {', '.join(group_by) or '()'}: "
                    + ", ".join(f"{f}({c}) AS {a}" for f, c, a in aggregates),
            estimated_cost=len(rows),
            children=(self.last_query_plan,),
        )
        return [
            key + tuple(compute(f, c, members) for f, c, _ in aggregates)
            for key, members in sorted(groups.items())
        ]

    def join(
        self,
        left_table: str,
        right_table: str,
        left_on: str,
        right_on: str,
        algorithm: str = "auto",
    ) -> list[tuple]:

        left = self.catalog.get_table(left_table)
        right = self.catalog.get_table(right_table)

        if left_on not in left.columns:
            raise ValueError(f"Unknown left join column: {left_on}")

        if right_on not in right.columns:
            raise ValueError(f"Unknown right join column: {right_on}")

        left_key = left.columns.index(left_on)
        right_key = right.columns.index(right_on)

        if algorithm not in {"auto", "hash", "nested_loop", "vectorized"}:
            raise ValueError(
                "Unsupported join algorithm. "
                "Choose 'auto', 'hash', 'nested_loop', or 'vectorized'."
            )

        left_count = left.row_count
        right_count = right.row_count

        if algorithm == "auto":
            self.last_join_plan = self.optimizer.choose_join_algorithm(
                left_count,
                right_count,
            )
            algorithm = self.last_join_plan.algorithm
        else:
            self.last_join_plan = None

        if algorithm == "hash":
            estimated_cost = self.optimizer.estimate_hash_join_cost(
                left_count, right_count
            )
        else:
            estimated_cost = self.optimizer.estimate_nested_loop_cost(
                left_count, right_count
            )

        left_scan = QueryPlan(
            operation="TableScan",
            table=left_table,
            estimated_cost=left_count,
        )

        right_scan = QueryPlan(
            operation="TableScan",
            table=right_table,
            estimated_cost=right_count,
        )

        self.last_query_plan = QueryPlan(
            operation={
                "hash": "HashJoin",
                "nested_loop": "NestedLoopJoin",
                "vectorized": "VectorizedJoin",
            }[algorithm],
            details=f"{left_table}.{left_on} = {right_table}.{right_on}",
            estimated_cost=estimated_cost,
            children=(left_scan, right_scan),
        )

        if algorithm == "hash":
            return hash_join(
                left.storage.scan(),
                right.storage.scan(),
                left_key,
                right_key,
            )

        if algorithm == "vectorized":
            return vectorized_join(
                left.storage.scan(),
                right.storage.scan(),
                left_key,
                right_key,
            )

        return nested_loop_join(
            left.storage.scan(),
            right.storage.scan(),
            left_key,
            right_key,
        )
