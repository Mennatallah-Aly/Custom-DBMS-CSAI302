import pytest

from storage.layouts import RowLayout, ColumnLayout
from query.catalog import Catalog
from query.engine import QueryEngine
from query.orm import ORM
from benchmarks.tpch.generate import generate
from benchmarks.tpch import queries


@pytest.fixture(scope="module")
def tables():
    return generate(scale=0.2, seed=1)


@pytest.fixture(params=[RowLayout, ColumnLayout])
def engine(request, tmp_path, tables):
    stores = []
    catalog = Catalog()
    for name, (columns, rows) in tables.items():
        store = request.param(tmp_path / f"{name}.db", columns)
        store.__enter__()
        for row in rows:
            store.insert(row)
        catalog.register_table(name, store)
        stores.append(store)
    yield QueryEngine(catalog)
    for store in stores:
        store.__exit__(None, None, None)


def _close(actual, expected):
    assert len(actual) == len(expected)
    for got, want in zip(actual, expected):
        assert list(got) == [pytest.approx(w, rel=1e-9) if isinstance(w, float) else w for w in want]


def test_generator_is_deterministic():
    assert generate(scale=0.1, seed=7) == generate(scale=0.1, seed=7)
    assert generate(scale=0.1, seed=7) != generate(scale=0.1, seed=8)


def test_generator_scale():
    assert len(generate(scale=1.0)["lineitem"][1]) == 6000


def test_q1_matches_reference(engine, tables):
    _close(queries.q1(ORM(engine)), queries.reference_q1(tables))


def test_q3_matches_reference(engine, tables):
    expected = queries.reference_q3(tables)
    assert expected, "Q3 parameters must select some rows at this scale"
    _close(queries.q3(ORM(engine), engine), expected)


def test_q6_matches_reference(engine, tables):
    assert queries.q6(ORM(engine)) == pytest.approx(queries.reference_q6(tables), rel=1e-9)
