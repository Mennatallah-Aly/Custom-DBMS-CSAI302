import pytest

from query.catalog import Catalog
from query.engine import QueryEngine


class FakeStorage:
    def __init__(self, columns, rows):
        self.columns = columns
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def scan(self, columns=None):
        if columns is None:
            return iter(self.rows)

        indices = [self.columns.index(c) for c in columns]
        return iter([
            tuple(row[i] for i in indices)
            for row in self.rows
        ])


@pytest.fixture
def engine():
    catalog = Catalog()

    students = FakeStorage(
        ("id", "name", "department_id"),
        [
            (1, "Ali", 10),
            (2, "Mona", 20),
            (3, "Sara", 10),
        ],
    )

    departments = FakeStorage(
        ("department_id", "department_name"),
        [
            (10, "CS"),
            (20, "AI"),
        ],
    )

    catalog.register_table("students", students)
    catalog.register_table("departments", departments)

    return QueryEngine(catalog)


def test_select_all_columns(engine):
    result = engine.select("students")

    assert result == [
        (1, "Ali", 10),
        (2, "Mona", 20),
        (3, "Sara", 10),
    ]


def test_select_specific_columns(engine):
    result = engine.select(
        "students",
        columns=["name", "id"],
    )

    assert result == [
        ("Ali", 1),
        ("Mona", 2),
        ("Sara", 3),
    ]


def test_select_with_where(engine):
    result = engine.select(
        "students",
        where={"department_id": 10},
    )

    assert result == [
        (1, "Ali", 10),
        (3, "Sara", 10),
    ]


def test_select_with_where_and_projection(engine):
    result = engine.select(
        "students",
        columns=["name"],
        where={"department_id": 10},
    )

    assert result == [("Ali",), ("Sara",)]


def test_select_unknown_table(engine):
    with pytest.raises(KeyError):
        engine.select("unknown")


def test_select_unknown_column(engine):
    with pytest.raises(ValueError):
        engine.select("students", columns=["age"])


def test_where_unknown_column(engine):
    with pytest.raises(ValueError):
        engine.select("students", where={"age": 20})


def test_join_with_hash(engine):
    result = engine.join(
        "students",
        "departments",
        "department_id",
        "department_id",
        algorithm="hash",
    )

    assert result == [
        (1, "Ali", 10, 10, "CS"),
        (2, "Mona", 20, 20, "AI"),
        (3, "Sara", 10, 10, "CS"),
    ]


def test_join_with_nested_loop(engine):
    result = engine.join(
        "students",
        "departments",
        "department_id",
        "department_id",
        algorithm="nested_loop",
    )

    assert result == [
        (1, "Ali", 10, 10, "CS"),
        (2, "Mona", 20, 20, "AI"),
        (3, "Sara", 10, 10, "CS"),
    ]


def test_join_unknown_column(engine):
    with pytest.raises(ValueError):
        engine.join(
            "students",
            "departments",
            "unknown",
            "department_id",
        )


def test_join_unsupported_algorithm(engine):
    with pytest.raises(ValueError):
        engine.join(
            "students",
            "departments",
            "department_id",
            "department_id",
            algorithm="invalid",
        )
def test_select_creates_query_plan(engine):
    engine.select(
        "students",
        columns=["name"],
        where={"department_id": 10},
    )

    plan = engine.last_query_plan

    assert plan.operation == "Project"
    assert plan.children[0].operation == "Filter"
    assert plan.children[0].children[0].operation == "TableScan"


def test_explain_select(engine):
    engine.select(
        "students",
        columns=["name"],
        where={"department_id": 10},
    )

    output = engine.explain()

    assert "Project" in output
    assert "Filter" in output
    assert "TableScan [students]" in output


def test_explain_join(engine):
    engine.join(
        "students",
        "departments",
        "department_id",
        "department_id",
        algorithm="hash",
    )

    output = engine.explain()

    assert "HashJoin" in output
    assert "TableScan [students]" in output
    assert "TableScan [departments]" in output


def test_auto_join_creates_optimizer_plan(engine):
    engine.join(
        "students",
        "departments",
        "department_id",
        "department_id",
        algorithm="auto",
    )

    assert engine.last_join_plan is not None
    assert engine.last_join_plan.algorithm == "hash"


def test_explain_before_execution_raises_error(engine):
    with pytest.raises(RuntimeError):
        engine.explain()
def test_join_with_vectorized(engine):
    result = engine.join(
        "students",
        "departments",
        "department_id",
        "department_id",
        algorithm="vectorized",
    )

    assert result == [
        (1, "Ali", 10, 10, "CS"),
        (2, "Mona", 20, 20, "AI"),
        (3, "Sara", 10, 10, "CS"),
    ]


def test_explain_vectorized_join(engine):
    engine.join(
        "students",
        "departments",
        "department_id",
        "department_id",
        algorithm="vectorized",
    )

    assert "VectorizedJoin" in engine.explain()
