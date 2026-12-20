import pytest

distributed = pytest.importorskip("distributed")

from integration.integrated_db import IntegratedDB  # noqa: E402


@pytest.fixture
def setup(tmp_path):
    with distributed.Cluster(tmp_path / "cluster", nodes=3, shards=3, replicas=2, dimension=2) as cluster:
        cluster.transact([distributed.Write("s1", "10"), distributed.Write("s2", "20"),
                          distributed.Write("s3", "30")])
        with IntegratedDB(tmp_path / "idb", cluster=cluster) as idb:
            idb.create_table("item", ["sku", "name"])
            with idb.transaction() as tx:
                tx.insert("item", ("s1", "tent"))
                tx.insert("item", ("s3", "kettle"))
            yield idb, cluster


def test_cluster_rows_queryable_via_orm(setup):
    idb, _ = setup
    assert idb.query("cluster").filter("value", ">=", "20").all() == [("s2", "20"), ("s3", "30")]


def test_join_local_and_cluster(setup):
    idb, _ = setup
    with idb.snapshot("item", "cluster") as engine:
        rows = engine.join("item", "cluster", "sku", "key", "hash")
    assert sorted((row[2], row[-1]) for row in rows) == [("kettle", "30"), ("tent", "10")]


def test_query_after_leader_stop(setup):
    idb, cluster = setup
    cluster.stop_node(cluster.leader)
    assert len(idb.query("cluster").all()) == 3
