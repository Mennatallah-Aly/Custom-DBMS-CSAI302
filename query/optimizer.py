"""Basic cost-based query optimizer."""

from dataclasses import dataclass


@dataclass(frozen=True)
class JoinPlan:
    algorithm: str
    estimated_cost: int
    left_rows: int
    right_rows: int


class QueryOptimizer:
    """Selects a join algorithm using estimated execution costs."""

    def estimate_nested_loop_cost(
        self,
        left_rows: int,
        right_rows: int,
    ) -> int:
        return left_rows * right_rows

    def estimate_hash_join_cost(
        self,
        left_rows: int,
        right_rows: int,
    ) -> int:
        return left_rows + right_rows

    def choose_join_algorithm(
        self,
        left_rows: int,
        right_rows: int,
    ) -> JoinPlan:
        if left_rows < 0 or right_rows < 0:
            raise ValueError("Row counts cannot be negative")

        nested_cost = self.estimate_nested_loop_cost(
            left_rows, right_rows
        )
        hash_cost = self.estimate_hash_join_cost(
            left_rows, right_rows
        )

        if nested_cost <= hash_cost:
            algorithm = "nested_loop"
            cost = nested_cost
        else:
            algorithm = "hash"
            cost = hash_cost

        return JoinPlan(
            algorithm=algorithm,
            estimated_cost=cost,
            left_rows=left_rows,
            right_rows=right_rows,
        )
