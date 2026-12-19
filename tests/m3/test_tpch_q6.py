import pytest

from storage.layouts import RowLayout, ColumnLayout
from query.catalog import Catalog
from query.engine import QueryEngine
from query.orm import ORM


@pytest.mark.parametrize("layout", [RowLayout, ColumnLayout])
def test_tpch_q6_correctness(layout, tmp_path):
    path = tmp_path / f"{layout.__name__}_tpch_q6.db"

    columns = ["shipdate", "extendedprice", "discount", "quantity"]

    with layout(path, columns) as storage:
        rows = [
            ("1994-01-01", 100, 0.06, 10),   # Included: 6
            ("1994-06-15", 200, 0.07, 23),   # Included: 14
            ("1994-12-31", 300, 0.05, 24),   # Excluded: quantity is not < 24
            ("1995-01-01", 400, 0.06, 10),   # Excluded: upper date boundary
            ("1994-02-01", 500, 0.04, 10),   # Excluded: discount too low
            ("1994-02-01", 600, 0.08, 10),   # Excluded: discount too high
            ("1993-12-31", 700, 0.06, 10),   # Excluded: before date range
            ("1994-03-01", 800, 0.06, 25),   # Excluded: quantity too high
            ("1994-04-01", 1000, 0.05, 1),   # Included: 50
        ]

        for row in rows:
            storage.insert(row)

        catalog = Catalog()
        catalog.register_table("lineitem", storage)
        orm = ORM(QueryEngine(catalog))

        result = (
            orm.table("lineitem")
            .filter("shipdate", ">=", "1994-01-01")
            .filter("shipdate", "<", "1995-01-01")
            .filter("discount", ">=", 0.05)
            .filter("discount", "<=", 0.07)
            .filter("quantity", "<", 24)
            .sum_product("extendedprice", "discount")
        )

        assert result == pytest.approx(70)
