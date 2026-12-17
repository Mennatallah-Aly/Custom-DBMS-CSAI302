import pytest

from storage.layouts import RowLayout, ColumnLayout
from query.catalog import Catalog
from query.engine import QueryEngine
from query.orm import ORM


@pytest.mark.parametrize("layout", [RowLayout, ColumnLayout])
def test_orm_returns_all_rows(layout, tmp_path):
    path = tmp_path / f"{layout.__name__}_orm_all.db"

    with layout(path, ["id", "name", "age"]) as storage:
        storage.insert((1, "Ali", 20))
        storage.insert((2, "Mona", 22))

        catalog = Catalog()
        catalog.register_table("students", storage)
        orm = ORM(QueryEngine(catalog))

        result = orm.table("students").all()

        assert result == [
            (1, "Ali", 20),
            (2, "Mona", 22),
        ]


@pytest.mark.parametrize("layout", [RowLayout, ColumnLayout])
def test_orm_select_columns(layout, tmp_path):
    path = tmp_path / f"{layout.__name__}_orm_select.db"

    with layout(path, ["id", "name", "age"]) as storage:
        storage.insert((1, "Ali", 20))
        storage.insert((2, "Mona", 22))

        catalog = Catalog()
        catalog.register_table("students", storage)
        orm = ORM(QueryEngine(catalog))

        result = orm.table("students").select("name").all()

        assert result == [("Ali",), ("Mona",)]


@pytest.mark.parametrize("layout", [RowLayout, ColumnLayout])
def test_orm_filter(layout, tmp_path):
    path = tmp_path / f"{layout.__name__}_orm_filter.db"

    with layout(path, ["id", "name", "age"]) as storage:
        storage.insert((1, "Ali", 20))
        storage.insert((2, "Mona", 22))
        storage.insert((3, "Sara", 19))

        catalog = Catalog()
        catalog.register_table("students", storage)
        orm = ORM(QueryEngine(catalog))

        result = orm.table("students").filter("age", ">=", 20).all()

        assert result == [
            (1, "Ali", 20),
            (2, "Mona", 22),
        ]


@pytest.mark.parametrize("layout", [RowLayout, ColumnLayout])
def test_orm_filter_then_select(layout, tmp_path):
    path = tmp_path / f"{layout.__name__}_orm_filter_select.db"

    with layout(path, ["id", "name", "age"]) as storage:
        storage.insert((1, "Ali", 20))
        storage.insert((2, "Mona", 22))
        storage.insert((3, "Sara", 19))

        catalog = Catalog()
        catalog.register_table("students", storage)
        orm = ORM(QueryEngine(catalog))

        result = (
            orm.table("students")
            .filter("age", ">", 20)
            .select("name")
            .all()
        )

        assert result == [("Mona",)]


@pytest.mark.parametrize(
    ("operator", "value", "expected"),
    [
        ("==", 20, [(1, "Ali", 20)]),
        ("!=", 20, [(2, "Mona", 22)]),
        ("<", 21, [(1, "Ali", 20)]),
        ("<=", 20, [(1, "Ali", 20)]),
        (">", 20, [(2, "Mona", 22)]),
        (">=", 22, [(2, "Mona", 22)]),
    ],
)
def test_orm_comparison_operators(
    operator, value, expected, tmp_path
):
    path = tmp_path / "orm_operators.db"

    with RowLayout(path, ["id", "name", "age"]) as storage:
        storage.insert((1, "Ali", 20))
        storage.insert((2, "Mona", 22))

        catalog = Catalog()
        catalog.register_table("students", storage)
        orm = ORM(QueryEngine(catalog))

        result = (
            orm.table("students")
            .filter("age", operator, value)
            .all()
        )

        assert result == expected


def test_orm_rejects_unknown_column(tmp_path):
    path = tmp_path / "orm_unknown_column.db"

    with RowLayout(path, ["id", "name"]) as storage:
        catalog = Catalog()
        catalog.register_table("students", storage)
        orm = ORM(QueryEngine(catalog))

        with pytest.raises(ValueError, match="Unknown column"):
            orm.table("students").filter("password", "==", "123")


def test_orm_rejects_unsupported_operator(tmp_path):
    path = tmp_path / "orm_bad_operator.db"

    with RowLayout(path, ["id", "name"]) as storage:
        catalog = Catalog()
        catalog.register_table("students", storage)
        orm = ORM(QueryEngine(catalog))

        with pytest.raises(ValueError, match="Unsupported operator"):
            orm.table("students").filter("name", "DROP TABLE", "students")


def test_orm_rejects_unknown_table(tmp_path):
    path = tmp_path / "orm_unknown_table.db"

    with RowLayout(path, ["id", "name"]) as storage:
        catalog = Catalog()
        engine = QueryEngine(catalog)
        orm = ORM(engine)

        with pytest.raises(KeyError, match="not registered"):
            orm.table("students")
