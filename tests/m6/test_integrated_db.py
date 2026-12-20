import pytest

from integration.integrated_db import IntegratedDB


@pytest.fixture
def idb(tmp_path):
    db = IntegratedDB(tmp_path / "idb")
    db.create_table("item", ["sku", "cat", "qty"], index_on=("cat", "qty"))
    with db.transaction() as tx:
        for i in range(20):
            tx.insert("item", (f"s{i}", "red" if i % 2 else "blue", i))
    yield db
    db.close()


def _skus(rows):
    return sorted(row[1] for row in rows)


def test_index_used_for_equality(idb):
    rows = idb.query("item").filter("cat", "==", "red").all()
    assert len(rows) == 10 and all(row[2] == "red" for row in rows)
    assert idb.explain().startswith("IndexLookup(item.cat)")


def test_index_range_lookup(idb):
    rows = idb.query("item").filter("qty", ">=", 5).filter("qty", "<", 8).all()
    assert _skus(rows) == ["s5", "s6", "s7"]
    assert "IndexLookup(item.qty)" in idb.explain()


def test_index_lookup_missing_key_returns_empty(idb):
    assert idb.query("item").filter("cat", "==", "green").all() == []


def test_unindexed_filter_falls_back_to_scan(idb):
    rows = idb.query("item").filter("sku", "==", "s3").all()
    assert _skus(rows) == ["s3"]
    assert not idb.explain().startswith("IndexLookup")


def test_update_moves_index_key(idb):
    row_id = idb.query("item").filter("sku", "==", "s1").all()[0][0]
    with idb.transaction() as tx:
        tx.update("item", row_id, {"cat": "green"})
    assert _skus(idb.query("item").filter("cat", "==", "green").all()) == ["s1"]
    assert "s1" not in _skus(idb.query("item").filter("cat", "==", "red").all())


def test_delete_removes_index_key(idb):
    row_id = idb.query("item").filter("sku", "==", "s3").all()[0][0]
    with idb.transaction() as tx:
        tx.delete("item", row_id)
    assert "s3" not in _skus(idb.query("item").filter("cat", "==", "red").all())


def test_rollback_leaves_index_clean(idb):
    with pytest.raises(RuntimeError):
        with idb.transaction() as tx:
            tx.insert("item", ("new", "green", 99))
            raise RuntimeError("abort")
    assert idb.query("item").filter("cat", "==", "green").all() == []


def test_crash_reopen_rebuilds_index(tmp_path, idb):
    before = idb.query("item").filter("cat", "==", "red").all()
    idb.db.simulate_crash()
    reopened = IntegratedDB(tmp_path / "idb")
    try:
        assert reopened.query("item").filter("cat", "==", "red").all() == before
        assert reopened.explain().startswith("IndexLookup(item.cat)")
    finally:
        reopened.close()


def test_aggregate_through_index(idb):
    assert idb.query("item").filter("cat", "==", "blue").aggregate(("count", "*", "n")) == [(10,)]


def test_join_over_snapshots(idb):
    idb.create_table("price", ["sku", "amount"])
    with idb.transaction() as tx:
        tx.insert("price", ("s2", 7.5))
    with idb.snapshot("item", "price"):
        rows = idb.engine.join("item", "price", "sku", "sku", "hash")
    assert [(row[1], row[-1]) for row in rows] == [("s2", 7.5)]


def test_null_and_mixed_types_in_indexed_column(tmp_path):
    db = IntegratedDB(tmp_path / "mixed")
    db.create_table("t", ["k", "v"], index_on=("v",))
    with db.transaction() as tx:
        tx.insert("t", ("a", "red"))
    with db.transaction() as tx:
        tx.insert("t", ("b", None))
        tx.insert("t", ("c", 5))
    assert [r[1] for r in db.query("t").filter("v", "==", None).all()] == ["b"]
    assert [r[1] for r in db.query("t").filter("v", "==", 5).all()] == ["c"]
    db.close()
    with IntegratedDB(tmp_path / "mixed") as reopened:  # rebuild must not fail on mixed keys
        assert [r[1] for r in reopened.query("t").filter("v", "==", "red").all()] == ["a"]


def test_lookup_with_other_type_returns_empty(idb):
    assert idb.query("item").filter("qty", "==", "5").all() == []
    assert idb.query("item").filter("cat", "==", None).all() == []


def test_commit_and_derived_update_are_atomic(idb, monkeypatch):
    seen = []
    with idb.transaction() as tx:
        tx.insert("item", ("s99", "red", 99))
        commit = tx.tx.commit
        monkeypatch.setattr(tx.tx, "commit", lambda: (seen.append(idb._derived_lock.locked()), commit())[1])
    assert seen == [True]
