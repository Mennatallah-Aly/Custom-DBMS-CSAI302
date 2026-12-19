import pytest

from storage.layouts import RowLayout, ColumnLayout
from query.catalog import Catalog
from query.engine import QueryEngine


@pytest.mark.parametrize("layout", [RowLayout, ColumnLayout])
def test_select_with_real_storage(layout, tmp_path):
    table_path = tmp_path / f"{layout.__name__}.db"

    with layout(table_path, ["id", "name", "department_id"]) as storage:
        storage.insert((1, "Ali", 10))
        storage.insert((2, "Mona", 20))
        storage.insert((3, "Sara", 10))

        catalog = Catalog()
        catalog.register_table("students", storage)
        engine = QueryEngine(catalog)

        result = engine.select(
            "students",
            columns=["name"],
            where={"department_id": 10},
        )

        assert result == [("Ali",), ("Sara",)]
        assert "TableScan [students]" in engine.explain()


@pytest.mark.parametrize("layout", [RowLayout, ColumnLayout])
def test_join_with_real_storage(layout, tmp_path):
    students_path = tmp_path / f"{layout.__name__}_students.db"
    departments_path = tmp_path / f"{layout.__name__}_departments.db"

    with layout(
        students_path,
        ["id", "name", "department_id"],
    ) as students:

        with layout(
            departments_path,
            ["department_id", "department_name"],
        ) as departments:

            students.insert((1, "Ali", 10))
            students.insert((2, "Mona", 20))
            students.insert((3, "Sara", 10))

            departments.insert((10, "CS"))
            departments.insert((20, "AI"))

            catalog = Catalog()
            catalog.register_table("students", students)
            catalog.register_table("departments", departments)

            engine = QueryEngine(catalog)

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

            assert "HashJoin" in engine.explain()


@pytest.mark.parametrize("layout", [RowLayout, ColumnLayout])
def test_select_after_reopening_storage(layout, tmp_path):
    table_path = tmp_path / f"{layout.__name__}_reopen.db"

    with layout(table_path, ["id", "name"]) as storage:
        storage.insert((1, "Ali"))
        storage.insert((2, "Mona"))

    with layout(table_path) as storage:
        catalog = Catalog()
        catalog.register_table("students", storage)

        engine = QueryEngine(catalog)

        assert engine.select("students") == [
            (1, "Ali"),
            (2, "Mona"),
        ]
