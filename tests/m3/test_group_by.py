import pytest

from storage.layouts import RowLayout, ColumnLayout
from query.catalog import Catalog
from query.engine import QueryEngine
from query.orm import ORM


@pytest.fixture(params=[RowLayout, ColumnLayout])
def orm(request, tmp_path):
    with request.param(tmp_path / "t.db", ["flag", "qty", "price"]) as storage:
        for row in [("A", 1, 10.0), ("A", 2, 20.0), ("R", 3, 30.0)]:
            storage.insert(row)
        catalog = Catalog()
        catalog.register_table("t", storage)
        yield ORM(QueryEngine(catalog))


def test_group_by_sum_count(orm):
    result = orm.table("t").group_by("flag").aggregate(("sum", "qty", "s"), ("count", "*", "n"))
    assert result == [("A", 3, 2), ("R", 3, 1)]


def test_avg_min_max(orm):
    result = (orm.table("t").filter("flag", "==", "A").group_by("flag")
              .aggregate(("avg", "price", "a"), ("min", "price", "lo"), ("max", "price", "hi")))
    assert result == [("A", 15.0, 10.0, 20.0)]


def test_aggregate_without_group_by(orm):
    assert orm.table("t").aggregate(("sum", "qty", "s")) == [(6,)]


def test_order_by_desc_limit(orm):
    assert orm.table("t").select("qty").order_by("-qty").limit(2).all() == [(3,), (2,)]


def test_order_by_alias(orm):
    assert orm.table("t").group_by("flag").order_by("-s").aggregate(("sum", "price", "s")) == [
        ("A", 30.0), ("R", 30.0)]  # tie keeps group order
    assert orm.table("t").group_by("flag").order_by("s").aggregate(("max", "qty", "s")) == [
        ("A", 2), ("R", 3)]
    result = orm.table("t").group_by("flag").order_by("-n").aggregate(("count", "*", "n"))
    assert result == [("A", 2), ("R", 1)]


def test_aggregate_empty_result(orm):
    assert orm.table("t").filter("qty", ">", 99).group_by("flag").aggregate(("sum", "qty", "s")) == []


def test_bad_aggregate_rejected(orm):
    with pytest.raises(ValueError):
        orm.table("t").aggregate(("median", "qty", "m"))
    with pytest.raises(ValueError):
        orm.table("t").aggregate(("sum", "nope", "s"))
    with pytest.raises(ValueError):
        orm.table("t").order_by("nope").all()
    with pytest.raises(ValueError):
        orm.table("t").limit(-1)


def test_sum_product_aggregate(orm):
    result = orm.table("t").group_by("flag").aggregate(("sum_product", ("qty", "price"), "sp"))
    assert result == [("A", 50.0), ("R", 90.0)]


def test_memory_table_feeds_orm():
    from query.memory_table import MemoryTable
    catalog = Catalog()
    catalog.register_table("m", MemoryTable(("a", "b"), [(1, 2), (3, 4)]))
    assert ORM(QueryEngine(catalog)).table("m").filter("a", ">", 1).select("b").all() == [(4,)]
