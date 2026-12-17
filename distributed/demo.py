"""Show cross-shard writes, exact search, leader termination and catch-up."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from . import Cluster, OutcomeUnknown, Write


def run(path: Path) -> dict:
    with Cluster(path, nodes=3, shards=3, replicas=2, dimension=3) as cluster:
        first = "sku-alpha"
        origin_shard = cluster.layout.shard(first)
        second = next(
            key for index in range(100)
            if cluster.layout.shard(key := f"sku-beta-{index}") != origin_shard
        )
        cluster.transact([Write(first, "10", (1, 0, 0)), Write(second, "20", (0, 1, 0))])
        original_leader = cluster.leader
        original_status = cluster.status()
        batch = [Write(first, "7", (1, 0, 0)), Write(second, "23", (0, 1, 0))]
        try:
            cluster.transact(batch, request_id="inventory-transfer", crash_after_decision=True)
        except OutcomeUnknown as exc:
            if exc.request_id != "inventory-transfer":
                raise RuntimeError("fault lost the retry ID") from exc
        else:
            raise RuntimeError("fault did not terminate the leader")
        results = cluster.get_many([first, second])
        if [row.value for row in results] != ["7", "23"] or cluster.leader == original_leader:
            raise RuntimeError("the two-key transfer was not recovered by another leader")
        failover_leader = cluster.leader
        index = cluster.transact(batch, request_id="inventory-transfer")
        cluster.start_node(original_leader)
        search = cluster.search((1, 0, 0), 2)
        if [hit.record.key for hit in search] != [first, second]:
            raise RuntimeError("unexpected vector result")
        healed = cluster.status()
        if len({node["applied"] for node in healed["nodes"].values()}) != 1:
            raise RuntimeError("the restarted node did not catch up")
        return {
            "shards": {key: cluster.layout.shard(key) for key in (first, second)},
            "replicas": healed["placement"],
            "initial_pids": {node: status["pid"] for node, status in original_status["nodes"].items()},
            "initial_leader": original_leader,
            "new_leader": failover_leader,
            "transaction_log_index": index,
            "inventory": {row.key: int(row.value) for row in results},
            "exact_top_k": [{"key": hit.record.key, "distance": hit.distance} for hit in search],
            "restarted_pid": healed["nodes"][original_leader]["pid"],
            "all_applied_indexes": {node: status["applied"] for node, status in healed["nodes"].items()},
        }


if __name__ == "__main__":
    with TemporaryDirectory(prefix="adb-m5-demo-") as directory:
        print(json.dumps(run(Path(directory)), indent=2))
