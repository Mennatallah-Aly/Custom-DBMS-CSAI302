
"""Vectorized query operators and join algorithms."""

from collections import defaultdict
from itertools import islice
from collections.abc import Callable, Iterable, Sequence
import numpy as np


def vectorized_select(
    rows: Iterable[tuple],
    predicate: Callable[[tuple], bool],
    batch_size: int = 1024,
) -> list[tuple]:
    """Filter rows in batches using a predicate."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    result = []
    batch = []

    for row in rows:
        batch.append(row)

        if len(batch) >= batch_size:
            result.extend(row for row in batch if predicate(row))
            batch.clear()

    result.extend(row for row in batch if predicate(row))
    return result


def vectorized_project(
    rows: Iterable[tuple],
    column_indices: Sequence[int],
) -> list[tuple]:
    """Project selected column positions using NumPy indexing."""
    indices = tuple(column_indices)

    if any(type(index) is not int or index < 0 for index in indices):
        raise ValueError("Column indices must be non-negative integers")

    data = [tuple(row) for row in rows]

    if not data:
        return []

    matrix = np.asarray(data, dtype=object)

    if any(index >= matrix.shape[1] for index in indices):
        raise ValueError("Column index is outside the row width")

    if not indices:
        return [tuple() for _ in data]

    projected = matrix[:, list(indices)]

    return [tuple(row) for row in projected]


def nested_loop_join(
    left_rows: Iterable[tuple],
    right_rows: Iterable[tuple],
    left_key: int,
    right_key: int,
) -> list[tuple]:
    """Join inputs using nested loops, buffering only the right input."""
    if left_key < 0 or right_key < 0:
        raise ValueError("Join key indices must be non-negative")

    right = list(right_rows)
    result = []

    for right_row in right:
        if right_key >= len(right_row):
            raise ValueError("Right join key is outside the row width")

    for left_row in left_rows:
        if left_key >= len(left_row):
            raise ValueError("Left join key is outside the row width")

        for right_row in right:
            if left_row[left_key] == right_row[right_key]:
                result.append(left_row + right_row)

    return result



def hash_join(
    left_rows: Iterable[tuple],
    right_rows: Iterable[tuple],
    left_key: int,
    right_key: int,
) -> list[tuple]:
    """Join two inputs using a hash table built from the right input."""
    if left_key < 0 or right_key < 0:
        raise ValueError("Join key indices must be non-negative")

    hash_table = defaultdict(list)

    for row in right_rows:
        if right_key >= len(row):
            raise ValueError("Right join key is outside the row width")

        key = row[right_key]

        if key is not None:
            hash_table[key].append(row)

    result = []

    for left_row in left_rows:
        if left_key >= len(left_row):
            raise ValueError("Left join key is outside the row width")

        key = left_row[left_key]

        if key is not None:
            for right_row in hash_table.get(key, []):
                result.append(left_row + right_row)

    return result


def vectorized_filter(
    rows: Iterable[tuple],
    conditions: dict[int, object],
    batch_size: int = 1024,
    operators: dict[int, str] | None = None,
) -> list[tuple]:
    """Filter rows in batches using NumPy comparison masks."""
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")

    if not isinstance(conditions, dict):
        raise TypeError("conditions must be a dictionary")

    if operators is None:
        operators = {}

    if not isinstance(operators, dict):
        raise TypeError("operators must be a dictionary")

    allowed = {"==", "!=", "<", "<=", ">", ">="}

    for column_index, operator in operators.items():
        if column_index not in conditions:
            raise ValueError("Every operator must have a matching condition")
        if operator not in allowed:
            raise ValueError(f"Unsupported operator: {operator}")

    result = []
    batch = []

    def process_batch(current_batch):
        if not current_batch:
            return []

        if not conditions:
            return list(current_batch)

        matrix = np.asarray(current_batch, dtype=object)
        mask = np.ones(len(current_batch), dtype=bool)

        for column_index, expected_value in conditions.items():
            if type(column_index) is not int or column_index < 0:
                raise ValueError(
                    "Column indices must be non-negative integers"
                )

            if column_index >= matrix.shape[1]:
                raise ValueError("Column index is outside the row width")

            operator = operators.get(column_index, "==")
            column_values = matrix[:, column_index]

            if operator == "==":
                comparison = np.equal(column_values, expected_value)
            elif operator == "!=":
                comparison = np.not_equal(column_values, expected_value)
            else:
                comparison = np.zeros(len(current_batch), dtype=bool)

                if expected_value is not None:
                    valid_positions = np.fromiter(
                        (value is not None for value in column_values),
                        dtype=bool,
                        count=len(column_values),
                    )
                    valid_values = column_values[valid_positions]

                    if operator == "<":
                        valid_comparison = np.less(
                            valid_values, expected_value
                        )
                    elif operator == "<=":
                        valid_comparison = np.less_equal(
                            valid_values, expected_value
                        )
                    elif operator == ">":
                        valid_comparison = np.greater(
                            valid_values, expected_value
                        )
                    else:
                        valid_comparison = np.greater_equal(
                            valid_values, expected_value
                        )

                    comparison[valid_positions] = valid_comparison

            mask &= comparison

        return [
            row for row, keep in zip(current_batch, mask) if keep
        ]

    for row in rows:
        batch.append(tuple(row))

        if len(batch) >= batch_size:
            result.extend(process_batch(batch))
            batch.clear()

    result.extend(process_batch(batch))
    return result


def vectorized_join(
    left_rows: Iterable[tuple],
    right_rows: Iterable[tuple],
    left_key: int,
    right_key: int,
    batch_size: int = 256,
) -> list[tuple]:
    """Perform a batched equality join while buffering only the right input."""
    if type(left_key) is not int or type(right_key) is not int:
        raise ValueError("Join key indices must be integers")

    if left_key < 0 or right_key < 0:
        raise ValueError("Join key indices must be non-negative")

    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")

    right = [tuple(row) for row in right_rows]

    if not right:
        return []

    if any(right_key >= len(row) for row in right):
        raise ValueError("Right join key is outside the row width")

    result = []
    left_iterator = iter(left_rows)

    while True:
        left_batch = []

        for _ in range(batch_size):
            try:
                left_batch.append(tuple(next(left_iterator)))
            except StopIteration:
                break

        if not left_batch:
            break

        if any(left_key >= len(row) for row in left_batch):
            raise ValueError("Left join key is outside the row width")

        left_keys = np.asarray(
            [row[left_key] for row in left_batch],
            dtype=object,
        )

        matches_by_left = [[] for _ in left_batch]

        for right_start in range(0, len(right), batch_size):
            right_batch = right[right_start:right_start + batch_size]

            right_keys = np.asarray(
                [row[right_key] for row in right_batch],
                dtype=object,
            )

            matches = np.equal(
                left_keys[:, np.newaxis],
                right_keys[np.newaxis, :],
            )

            matches &= (left_keys[:, np.newaxis] != None)
            matches &= (right_keys[np.newaxis, :] != None)

            left_indices, right_indices = np.nonzero(matches)

            for i, j in zip(left_indices, right_indices):
                matches_by_left[i].append(right_start + j)

        for i, right_indices in enumerate(matches_by_left):
            for j in right_indices:
                result.append(left_batch[i] + right[j])

    return result
from numbers import Number


def vectorized_sum(
    rows: Iterable[tuple],
    column_index: int,
    batch_size: int = 1024,
) -> Number:
    """Calculate the sum of a numeric column in batches using NumPy."""
    if type(column_index) is not int or column_index < 0:
        raise ValueError("Column index must be a non-negative integer")

    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")

    total = 0
    batch = []

    def process_batch(current_batch):
        if not current_batch:
            return 0

        matrix = np.asarray(current_batch, dtype=object)

        if column_index >= matrix.shape[1]:
            raise ValueError("Column index is outside the row width")

        values = matrix[:, column_index]
        valid_values = [value for value in values if value is not None]

        if not valid_values:
            return 0

        if any(
            isinstance(value, bool) or not isinstance(value, Number)
            for value in valid_values
        ):
            raise TypeError("SUM requires numeric values")

        return np.sum(np.asarray(valid_values, dtype=object))

    for row in rows:
        batch.append(tuple(row))

        if len(batch) >= batch_size:
            total += process_batch(batch)
            batch.clear()

    total += process_batch(batch)
    return total
def vectorized_sum_product(
    rows: Iterable[tuple],
    left_column: int,
    right_column: int,
    batch_size: int = 1024,
) -> Number:
    """Calculate SUM(left_column * right_column) in batches."""
    if (
        type(left_column) is not int
        or type(right_column) is not int
        or left_column < 0
        or right_column < 0
    ):
        raise ValueError("Column indices must be non-negative integers")

    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")

    total = 0
    batch = []

    def process_batch(current_batch):
        if not current_batch:
            return 0

        matrix = np.asarray(current_batch, dtype=object)

        if max(left_column, right_column) >= matrix.shape[1]:
            raise ValueError("Column index is outside the row width")

        left_values = matrix[:, left_column]
        right_values = matrix[:, right_column]

        products = []

        for left_value, right_value in zip(left_values, right_values):
            if left_value is None or right_value is None:
                continue

            if (
                isinstance(left_value, bool)
                or isinstance(right_value, bool)
                or not isinstance(left_value, Number)
                or not isinstance(right_value, Number)
            ):
                raise TypeError("SUM product requires numeric values")

            products.append(left_value * right_value)

        if not products:
            return 0

        return np.sum(np.asarray(products, dtype=object))

    for row in rows:
        batch.append(tuple(row))

        if len(batch) >= batch_size:
            total += process_batch(batch)
            batch.clear()

    total += process_batch(batch)
    return total
