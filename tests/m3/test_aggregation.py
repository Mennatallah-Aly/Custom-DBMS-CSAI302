import pytest

from storage.layouts import RowLayout, ColumnLayout
from query.catalog import Catalog
from query.engine import QueryEngine
from query.orm import ORM


@pytest.mark.parametrize("layout", [RowLayout, ColumnLayout])
def test_orm_sum_product(layout, tmp_path):
    path = tmp_path / f"{layout.__name__}_sum_product.db"

    with layout(
        path,
        ["id", "extendedprice", "discount", "quantity"],
    ) as storage:
        storage.insert((1, 100, 0.10, 10))
        storage.insert((2, 200, 0.20, 20))
        storage.insert((3, 300, 0.05, 30))

        catalog = Catalog()
        catalog.register_table("lineitem", storage)
        orm = ORM(QueryEngine(catalog))

        result = (
            orm.table("lineitem")
            .filter("quantity", "<", 25)
            .sum_product("extendedprice", "discount")
        )

        assert result == pytest.approx(50)


def test_orm_sum_product_multiple_filters(tmp_path):
    path = tmp_path / "sum_product_filters.db"

    with RowLayout(
        path,
        ["id", "price", "discount", "quantity"],
    ) as storage:
        storage.insert((1, 100, 0.10, 10))
        storage.insert((2, 200, 0.20, 20))
        storage.insert((3, 300, 0.05, 30))

        catalog = Catalog()
        catalog.register_table("lineitem", storage)
        orm = ORM(QueryEngine(catalog))

        result = (
            orm.table("lineitem")
            .filter("quantity", ">=", 10)
            .filter("quantity", "<", 25)
            .filter("discount", ">=", 0.10)
            .sum_product("price", "discount")
        )

        assert result == pytest.approx(50)


def test_orm_sum_product_empty_result(tmp_path):
    path = tmp_path / "sum_product_empty.db"

    with RowLayout(path, ["price", "discount", "quantity"]) as storage:
        storage.insert((100, 0.10, 10))

        catalog = Catalog()
        catalog.register_table("lineitem", storage)
        orm = ORM(QueryEngine(catalog))

        result = (
            orm.table("lineitem")
            .filter("quantity", ">", 100)
            .sum_product("price", "discount")
        )

        assert result == 0


def test_orm_sum_product_unknown_column(tmp_path):
    path = tmp_path / "sum_product_unknown.db"

    with RowLayout(path, ["price", "discount"]) as storage:
        catalog = Catalog()
        catalog.register_table("lineitem", storage)
        orm = ORM(QueryEngine(catalog))

        with pytest.raises(ValueError, match="Unknown column"):
            orm.table("lineitem").sum_product("missing", "discount")
