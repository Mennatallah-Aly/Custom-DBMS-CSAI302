import pytest

from query.optimizer import QueryOptimizer


@pytest.fixture
def optimizer():
    return QueryOptimizer()


def test_hash_join_selected_for_large_tables(optimizer):
    plan = optimizer.choose_join_algorithm(100, 200)
    assert plan.algorithm == "hash"
    assert plan.estimated_cost == 300


def test_nested_loop_selected_for_small_tables(optimizer):
    plan = optimizer.choose_join_algorithm(1, 1)
    assert plan.algorithm == "nested_loop"
    assert plan.estimated_cost == 1


def test_nested_loop_selected_for_empty_left_table(optimizer):
    plan = optimizer.choose_join_algorithm(0, 100)
    assert plan.algorithm == "nested_loop"


def test_zero_rows(optimizer):
    plan = optimizer.choose_join_algorithm(0, 0)
    assert plan.algorithm == "nested_loop"
    assert plan.estimated_cost == 0


@pytest.mark.parametrize(
    "left_rows,right_rows",
    [(-1, 10), (10, -1), (-1, -1)],
)
def test_negative_row_counts_rejected(
    optimizer, left_rows, right_rows
):
    with pytest.raises(ValueError):
        optimizer.choose_join_algorithm(left_rows, right_rows)


def test_join_plan_contains_row_counts(optimizer):
    plan = optimizer.choose_join_algorithm(20, 30)
    assert plan.left_rows == 20
    assert plan.right_rows == 30
