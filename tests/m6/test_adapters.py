from query.catalog import Catalog
from query.engine import QueryEngine
from query.orm import ORM
from transactions import Database
from integration.adapters import SnapshotTable


def _db(tmp_path):
    db = Database(tmp_path / "db")
    db.create_table("item", ["sku", "qty"])
    with db.transaction() as tx:
        tx.insert("item", ("a", 1))
        tx.insert("item", ("b", 5))
    return db


def test_snapshot_registers_in_catalog_and_selects(tmp_path):
    db = _db(tmp_path)
    tx = db.begin("REPEATABLE READ")
    catalog = Catalog()
    catalog.register_table("item", SnapshotTable(tx, "item"))
    rows = ORM(QueryEngine(catalog)).table("item").filter("qty", ">", 2).select("sku").all()
    assert rows == [("b",)]
    assert catalog.get_table("item").columns == ("row_id", "sku", "qty")
    tx.commit()
    db.close()


def test_snapshot_isolation(tmp_path):
    db = _db(tmp_path)
    reader = db.begin("REPEATABLE READ")
    table = SnapshotTable(reader, "item")
    with db.transaction() as writer:
        writer.insert("item", ("c", 9))
    assert [row[1] for row in table.scan()] == ["a", "b"]
    assert len(table) == 2
    reader.commit()
    db.close()


def test_row_ids_restrict_scan(tmp_path):
    db = _db(tmp_path)
    tx = db.begin("REPEATABLE READ")
    all_ids = [row[0] for row in SnapshotTable(tx, "item").scan()]
    table = SnapshotTable(tx, "item", row_ids=[all_ids[1], 999])
    assert list(table.scan(columns=["sku"])) == [("b",)]
    tx.commit()
    db.close()
