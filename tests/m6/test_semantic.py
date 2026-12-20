import pytest

from integration.integrated_db import IntegratedDB
from vector.embed import HashEmbedder

TEXTS = {
    "outdoor": ["waterproof rain jacket for hiking", "lightweight camping tent", "insulated sleeping bag for camping"],
    "kitchen": ["stainless steel frying pan", "electric kettle for tea", "non-stick cooking pan"],
    "tools": ["cordless power drill", "heavy-duty toolbox", "precision screwdriver set"],
}


def _open(path):
    return IntegratedDB(path, embedder=HashEmbedder())


@pytest.fixture
def idb(tmp_path):
    db = _open(tmp_path / "s")
    db.create_table("product", ["name", "category"], index_on=("category",), embed_column="name")
    with db.transaction() as tx:
        for category, names in TEXTS.items():
            for name in names:
                tx.insert("product", (name, category))
    yield db
    db.close()


def _names(hits):
    return [row[1] for row, _ in hits]


def test_semantic_returns_top_match(idb):
    hits = idb.semantic("product", "waterproof jacket", k=3)
    assert _names(hits)[0] == "waterproof rain jacket for hiking"
    assert hits[0][1] >= hits[1][1] >= hits[2][1]


def test_hybrid_respects_filter(idb):
    hits = idb.semantic("product", "camping tent", k=2, filters=[("category", "==", "kitchen")])
    assert len(hits) == 2 and all(row[2] == "kitchen" for row, _ in hits)


def test_hybrid_fewer_than_k_matches(idb):
    hits = idb.semantic("product", "drill", k=10, filters=[("category", "==", "tools")])
    assert sorted(_names(hits)) == sorted(TEXTS["tools"])
    assert idb.semantic("product", "drill", k=5, filters=[("category", "==", "none")]) == []


def test_update_text_changes_vector(idb):
    row_id = idb.query("product").filter("name", "==", "heavy-duty toolbox").all()[0][0]
    with idb.transaction() as tx:
        tx.update("product", row_id, {"name": "garden hose for watering flowers"})
    assert _names(idb.semantic("product", "garden hose watering", k=1)) == ["garden hose for watering flowers"]


def test_update_other_column_keeps_vector(idb):
    row_id = idb.query("product").filter("name", "==", "electric kettle for tea").all()[0][0]
    with idb.transaction() as tx:
        tx.update("product", row_id, {"category": "appliances"})
    hits = idb.semantic("product", "electric kettle tea", k=1)
    assert _names(hits) == ["electric kettle for tea"] and hits[0][0][2] == "appliances"


def test_delete_removes_vector(idb):
    row_id = idb.query("product").filter("name", "==", "lightweight camping tent").all()[0][0]
    with idb.transaction() as tx:
        tx.delete("product", row_id)
    assert "lightweight camping tent" not in _names(idb.semantic("product", "camping tent", k=9))


def test_insert_then_delete_in_one_transaction(idb):
    with idb.transaction() as tx:
        row_id = tx.insert("product", ("temporary banana boat", "outdoor"))
        tx.delete("product", row_id)
    assert "temporary banana boat" not in _names(idb.semantic("product", "banana boat", k=9))


def test_rollback_leaves_vectors_clean(idb):
    with pytest.raises(RuntimeError):
        with idb.transaction() as tx:
            tx.insert("product", ("banana split bowl", "kitchen"))
            raise RuntimeError("abort")
    assert "banana split bowl" not in _names(idb.semantic("product", "banana split", k=9))


def test_crash_reopen_restores_semantic(tmp_path, idb):
    before = idb.semantic("product", "cooking pan", k=3)
    idb.db.simulate_crash()
    with _open(tmp_path / "s") as reopened:
        assert reopened.vector_source["product"] == "rebuild"
        assert reopened.semantic("product", "cooking pan", k=3) == before


def test_snapshot_load_equals_rebuild(tmp_path, idb):
    before = idb.semantic("product", "camping", k=4)
    idb.save_vector_snapshot()
    idb.close()
    with _open(tmp_path / "s") as reopened:
        assert reopened.vector_source["product"] == "snapshot"
        assert reopened.semantic("product", "camping", k=4) == before


def test_stale_snapshot_triggers_rebuild(tmp_path, idb):
    idb.save_vector_snapshot()
    row_id = idb.query("product").filter("name", "==", "cordless power drill").all()[0][0]
    with idb.transaction() as tx:
        tx.update("product", row_id, {"name": "wooden chess board"})
    idb.close()
    with _open(tmp_path / "s") as reopened:
        assert reopened.vector_source["product"] == "rebuild"
        assert _names(reopened.semantic("product", "chess board", k=1)) == ["wooden chess board"]


def test_model_mismatch_rejected(tmp_path, idb):
    idb.close()
    with pytest.raises(ValueError):
        IntegratedDB(tmp_path / "s", embedder=HashEmbedder(dim=32))
