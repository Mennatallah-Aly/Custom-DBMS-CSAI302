import importlib.util

from integration import demo
from vector.embed import HashEmbedder

HAS_M5 = importlib.util.find_spec("distributed") is not None


def test_demo_runs_small(tmp_path):
    report = demo.run(tmp_path, n_products=200, embedder=HashEmbedder(), with_cluster=HAS_M5)
    assert set(report) >= {"loaded", "transactions", "queries", "plan", "recovery", "failover", "semantic"}
    assert report["loaded"]["product"] == 200
    assert report["transactions"]["committed"] > 0
    assert report["recovery"]["conserved"] is True
    assert report["recovery"]["loser_undone"] is True
    assert report["semantic"]["filtered"] and all(
        row["category"] == "outdoor" for row in report["semantic"]["filtered"])
    assert report["failover"]["ran"] is HAS_M5
