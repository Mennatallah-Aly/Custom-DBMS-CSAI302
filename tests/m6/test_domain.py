from integration import domain
from integration.integrated_db import IntegratedDB


def test_generate_is_deterministic():
    assert domain.generate(50, seed=3) == domain.generate(50, seed=3)
    assert domain.generate(50, seed=3) != domain.generate(50, seed=4)


def test_row_counts():
    data = domain.generate(40)
    assert len(data["warehouse"]) == 10
    assert len(data["product"]) == 40
    assert len(data["stock"]) == 40 * 3
    assert len(data["shipment"]) == 40 * 2
    assert len({row[2] for row in data["product"]}) >= 8


def test_load_into_integrated_db(tmp_path):
    data = domain.generate(60)
    category = data["product"][0][2]
    expected = sum(1 for row in data["product"] if row[2] == category)
    with IntegratedDB(tmp_path / "w") as idb:
        domain.load(idb, data, batch=25)
        rows = idb.query("product").filter("category", "==", category).all()
        assert len(rows) == expected
        assert idb.explain().startswith("IndexLookup(product.category)")
