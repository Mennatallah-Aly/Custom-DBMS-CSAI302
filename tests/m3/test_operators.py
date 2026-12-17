import pytest

from query.operators import (
    vectorized_select,
    vectorized_project,
    nested_loop_join,
    hash_join,
    vectorized_filter,
    vectorized_join,
)


def test_vectorized_select():
    rows = [(1, "Ali"), (2, "Mona"), (3, "Sara")]
    result = vectorized_select(
        rows,
        predicate=lambda row: row[0] > 1,
        batch_size=2,
    )
    assert result == [(2, "Mona"), (3, "Sara")]


def test_vectorized_select_invalid_batch_size():
    with pytest.raises(ValueError):
        vectorized_select([], lambda row: True, batch_size=0)


def test_vectorized_project():
    rows = [(1, "Ali", 20), (2, "Mona", 22)]
    result = vectorized_project(rows, [0, 2])
    assert result == [(1, 20), (2, 22)]


def test_vectorized_project_invalid_index():
    with pytest.raises(ValueError):
        vectorized_project([(1, "Ali")], [3])


def test_nested_loop_join():
    left = [(1, "Ali"), (2, "Mona")]
    right = [(1, "CS"), (2, "AI")]
    result = nested_loop_join(left, right, 0, 0)
    assert result == [
        (1, "Ali", 1, "CS"),
        (2, "Mona", 2, "AI"),
    ]


def test_hash_join():
    left = [(1, "Ali"), (2, "Mona")]
    right = [(1, "CS"), (2, "AI")]
    result = hash_join(left, right, 0, 0)
    assert result == [
        (1, "Ali", 1, "CS"),
        (2, "Mona", 2, "AI"),
    ]


def test_hash_join_ignores_null_keys():
    left = [(None, "Ali"), (1, "Mona")]
    right = [(None, "CS"), (1, "AI")]
    result = hash_join(left, right, 0, 0)
    assert result == [(1, "Mona", 1, "AI")]


def test_vectorized_filter_numeric_conditions():
    rows = [
        (1, "Ali"),
        (2, "Mona"),
        (3, "Sara"),
        (4, "Omar"),
    ]

    result = vectorized_filter(
        rows,
        conditions={0: 2},
        batch_size=2,
    )

    assert result == [(2, "Mona")]


def test_vectorized_filter_multiple_conditions():
    rows = [
        (1, "CS"),
        (2, "AI"),
        (3, "CS"),
        (4, "AI"),
    ]

    result = vectorized_filter(
        rows,
        conditions={0: 3, 1: "CS"},
        batch_size=2,
    )

    assert result == [(3, "CS")]


def test_vectorized_filter_supports_none():
    rows = [
        (1, None),
        (2, "AI"),
        (3, None),
    ]

    result = vectorized_filter(
        rows,
        conditions={1: None},
        batch_size=2,
    )

    assert result == [(1, None), (3, None)]


def test_vectorized_filter_empty_conditions():
    rows = [(1, "Ali"), (2, "Mona")]

    assert vectorized_filter(rows, {}) == rows


def test_vectorized_join_duplicate_keys():
    left = [(1, "Ali"), (1, "Mona"), (2, "Sara")]
    right = [(1, "CS"), (1, "AI"), (2, "IT")]

    result = vectorized_join(left, right, 0, 0)

    assert result == [
        (1, "Ali", 1, "CS"),
        (1, "Ali", 1, "AI"),
        (1, "Mona", 1, "CS"),
        (1, "Mona", 1, "AI"),
        (2, "Sara", 2, "IT"),
    ]


def test_vectorized_join_ignores_null_keys():
    left = [(None, "Ali"), (1, "Mona")]
    right = [(None, "CS"), (1, "AI")]

    assert vectorized_join(left, right, 0, 0) == [
        (1, "Mona", 1, "AI")
    ]


def test_vectorized_join_unmatched_keys():
    left = [(1, "Ali"), (2, "Mona")]
    right = [(3, "CS"), (4, "AI")]

    assert vectorized_join(left, right, 0, 0) == []


def test_vectorized_join_preserves_left_and_right_order():
    left = [(2, "Mona"), (1, "Ali")]
    right = [(1, "AI"), (2, "CS")]

    assert vectorized_join(left, right, 0, 0) == [
        (2, "Mona", 2, "CS"),
        (1, "Ali", 1, "AI"),
    ]

def test_vectorized_project_repeated_columns():
    rows = [
        (1, "Ali", 20),
        (2, "Mona", 21),
    ]

    result = vectorized_project(rows, [1, 0, 1])

    assert result == [
        ("Ali", 1, "Ali"),
        ("Mona", 2, "Mona"),
    ]


def test_vectorized_project_empty_columns():
    rows = [
        (1, "Ali"),
        (2, "Mona"),
    ]

    result = vectorized_project(rows, [])

    assert result == [(), ()]


def test_vectorized_project_empty_rows():
    result = vectorized_project([], [0, 1])

    assert result == []


def test_vectorized_project_out_of_range():
    rows = [(1, "Ali")]

    with pytest.raises(ValueError):
        vectorized_project(rows, [2])

def test_vectorized_join_uses_multiple_batches():
    left = [(i, f"L{i}") for i in range(1, 8)]
    right = [(i, f"R{i}") for i in range(1, 8)]

    result = vectorized_join(
        left, right, 0, 0, batch_size=2
    )

    assert result == [
        (i, f"L{i}", i, f"R{i}")
        for i in range(1, 8)
    ]


def test_vectorized_join_invalid_batch_size():
    with pytest.raises(ValueError):
        vectorized_join([], [], 0, 0, batch_size=0)


def test_vectorized_join_invalid_key_index():
    with pytest.raises(ValueError):
        vectorized_join([(1,)], [(1,)], -1, 0)


def test_vectorized_join_key_out_of_range():
    with pytest.raises(ValueError):
        vectorized_join([(1,)], [(1,)], 1, 0)


def test_vectorized_join_duplicate_matches_across_batches():
    left = [
        (1, "L1"),
        (2, "L2"),
    ]

    right = [
        (1, "R1"),
        (1, "R2"),
        (1, "R3"),
        (2, "R4"),
        (1, "R5"),
    ]

    result = vectorized_join(
        left,
        right,
        left_key=0,
        right_key=0,
        batch_size=2,
    )

    assert result == [
        (1, "L1", 1, "R1"),
        (1, "L1", 1, "R2"),
        (1, "L1", 1, "R3"),
        (1, "L1", 1, "R5"),
        (2, "L2", 2, "R4"),
    ]

@pytest.mark.parametrize(
    "operator, value, expected",
    [
        ("==", 20, [(20, "B")]),
        ("!=", 20, [(10, "A"), (30, "C")]),
        ("<", 20, [(10, "A")]),
        ("<=", 20, [(10, "A"), (20, "B")]),
        (">", 20, [(30, "C")]),
        (">=", 20, [(20, "B"), (30, "C")]),
    ],
)
def test_vectorized_filter_comparison_operators(
    operator, value, expected
):
    rows = [(10, "A"), (20, "B"), (30, "C")]

    result = vectorized_filter(
        rows,
        {0: value},
        operators={0: operator},
    )

    assert result == expected


def test_vectorized_filter_ordered_comparison_with_none():
    rows = [(10,), (None,), (20,)]

    result = vectorized_filter(
        rows,
        {0: 15},
        operators={0: ">"},
    )

    assert result == [(20,)]


def test_vectorized_filter_equality_with_none():
    rows = [(10,), (None,), (20,)]

    result = vectorized_filter(
        rows,
        {0: None},
        operators={0: "=="},
    )

    assert result == [(None,)]


def test_vectorized_filter_inequality_with_none():
    rows = [(10,), (None,), (20,)]

    result = vectorized_filter(
        rows,
        {0: None},
        operators={0: "!="},
    )

    assert result == [(10,), (20,)]
