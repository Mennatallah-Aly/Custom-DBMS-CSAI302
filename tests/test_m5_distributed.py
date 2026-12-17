from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from distributed import Cluster, OutcomeUnknown, Unavailable, Write
from distributed.model import Layout
from distributed.raft import Entry, RaftPeer
from transactions import Database, IsolationLevel, RowTooLargeError


def shard_key(cluster, shard, prefix="record"):
    return next(
        key for number in range(10000)
        if cluster.layout.shard(key := f"{prefix}-{number}") == shard
    )


class RaftTests(unittest.TestCase):
    def test_stale_candidate_cannot_win_and_vote_persists(self):
        with TemporaryDirectory() as root:
            layout = Layout(3, 3, 2, 2)
            path = Path(root)
            peer = RaftPeer(path, layout, 0)
            try:
                self.assertEqual(peer.append_entries(1, 0, 0, (Entry(1),), 0).matched, 1)
                self.assertEqual(peer.request_vote(2, 1, 0, 0), (2, False))
                self.assertEqual(peer.request_vote(2, 1, 1, 1), (2, True))
            finally:
                peer.close()
            peer = RaftPeer(path, layout, 0)
            try:
                self.assertEqual(peer.request_vote(2, 2, 1, 1), (2, False))
                self.assertEqual(peer.request_vote(2, 1, 1, 1), (2, True))
                self.assertEqual(peer.append_entries(1, 0, 0, (), 0).matched, None)
            finally:
                peer.close()

    def test_conflict_retry_preserves_committed_prefix(self):
        with TemporaryDirectory() as root:
            peer = RaftPeer(Path(root), Layout(3, 3, 2, 2), 0)
            try:
                peer.append_entries(1, 0, 0, (Entry(1), Entry(1, "old")), 1)
                conflict = peer.append_entries(2, 2, 2, (), 1)
                self.assertIsNone(conflict.matched)
                self.assertEqual(conflict.next_index, 1)
                reply = peer.append_entries(2, 1, 1, (Entry(2, "new"),), 2)
                self.assertEqual(reply.matched, 2)
                self.assertIsNone(peer.request("old"))
                self.assertEqual(peer.request("new")[0], 2)
                with self.assertRaisesRegex(RuntimeError, "committed"):
                    peer.append_entries(3, 0, 0, (Entry(3),), 0)
            finally:
                peer.close()

    def test_follower_does_not_commit_unmatched_trailing_entries(self):
        with TemporaryDirectory() as root:
            peer = RaftPeer(Path(root), Layout(3, 3, 2, 2), 0)
            try:
                peer.append_entries(1, 0, 0, (Entry(1), Entry(1, "old")), 0)
                peer.append_entries(2, 1, 1, (), 2)
                self.assertEqual(peer.status().committed, 1)
            finally:
                peer.close()


class ClusterTests(unittest.TestCase):
    def setUp(self):
        self.work = TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.cluster = Cluster(self.work.name, nodes=3, shards=3, dimension=2, processes=False)
        self.addCleanup(self.cluster.close)

    def test_writes_are_physically_sharded_and_survive_reopen(self):
        keys = [shard_key(self.cluster, shard) for shard in range(3)]
        command = tuple(Write(key, f"value-{shard}", (shard, 0)) for shard, key in enumerate(keys))
        index = self.cluster.transact(command, request_id="populate")
        self.assertEqual(self.cluster.transact(command, request_id="populate"), index)
        with self.assertRaisesRegex(ValueError, "different writes"):
            self.cluster.transact([Write(keys[0], "different")], request_id="populate")
        for shard, key in enumerate(keys):
            for node in self.cluster.layout.placement(shard):
                self.assertEqual(self.cluster.replica_snapshot(node, shard)[0].key, key)
        self.cluster.close()

        # Inspect the actual M4 storage on each node, including missing non-local rows.
        for node in range(3):
            with Database(Path(self.work.name) / f"node-{node}" / "db") as database:
                with database.transaction(IsolationLevel.READ_COMMITTED) as tx:
                    stored = {row[1] for _, row in tx.scan("m5_rows")}
                    expected = {
                        key for shard, key in enumerate(keys) if node in self.cluster.layout.placement(shard)
                    }
                    self.assertEqual(stored, expected)
                    self.assertIn(index, [row[0] for _, row in tx.scan("m5_progress")])

        with Cluster(self.work.name, dimension=2, processes=False) as reopened:
            self.assertEqual([row.key for row in reopened.get_many(keys)], keys)
            self.assertEqual(reopened.transact(command, request_id="populate"), index)
            reopened.transact([Write(keys[0], None), Write(keys[1], "updated", (9, 1))])
            gone, updated = reopened.get_many(keys[:2])
            self.assertIsNone(gone)
            self.assertEqual(updated.vector, (9, 1))

    def test_minority_cannot_serve_then_majority_elects_and_heals(self):
        key = shard_key(self.cluster, 0)
        self.cluster.transact([Write(key, "first")])
        leader = self.cluster.leader
        self.cluster.partition((0,), (1,), (2,))
        self.assertFalse(self.cluster.elect(leader))
        with self.assertRaises(Unavailable):
            self.cluster.get_many([key])
        with self.assertRaises(Unavailable):
            self.cluster.transact([Write(key, "should not appear")])
        majority = tuple(node for node in range(3) if node != leader)
        self.cluster.partition((leader,), majority)
        self.cluster.transact([Write(key, "majority")])
        self.assertIn(self.cluster.leader, majority)
        self.assertEqual(self.cluster.get_many([key])[0].value, "majority")
        self.cluster.heal()
        self.cluster.scan()
        replicas = self.cluster.layout.placement(self.cluster.layout.shard(key))
        self.assertTrue(all(self.cluster.replica_snapshot(node, 0)[0].value == "majority" for node in replicas))

    def test_leader_stops_after_decision_and_retry_is_idempotent(self):
        first = shard_key(self.cluster, 0)
        second = shard_key(self.cluster, 1)
        self.cluster.transact([Write(first, "10"), Write(second, "20")])
        leader = self.cluster.leader
        new = [Write(first, "7"), Write(second, "23")]
        with self.assertRaises(OutcomeUnknown):
            self.cluster.transact(new, request_id="transfer", crash_after_decision=True)
        observed = self.cluster.get_many((first, second))
        self.assertEqual(tuple(row.value for row in observed), ("7", "23"))
        self.assertNotEqual(self.cluster.leader, leader)
        index = self.cluster.transact(new, request_id="transfer")
        self.assertEqual(self.cluster.transact(new, request_id="transfer"), index)
        self.cluster.start_node(leader)
        self.cluster.scan()
        progress = self.cluster.status()["nodes"]
        self.assertEqual(len({node["applied"] for node in progress.values()}), 1)

    def test_unreplicated_batch_stays_invisible_and_can_be_retried(self):
        a, b = shard_key(self.cluster, 0), shard_key(self.cluster, 1)
        self.cluster.transact([Write(a, "before-a"), Write(b, "before-b")])
        leader = self.cluster.leader
        append = self.cluster._call

        def stop_after_local_append(node, method, *args):
            result = append(node, method, *args)
            if method == "append_local":
                self.cluster._peers[leader].stop(crash=True)
            return result

        command = [Write(a, "after-a"), Write(b, "after-b")]
        with patch.object(self.cluster, "_call", side_effect=stop_after_local_append):
            with self.assertRaises(OutcomeUnknown) as caught:
                self.cluster.transact(command, request_id="retry-me")
        self.assertEqual(caught.exception.request_id, "retry-me")
        self.assertEqual([row.value for row in self.cluster.get_many([a, b])], ["before-a", "before-b"])
        self.cluster.start_node(leader)
        self.cluster.scan()
        self.cluster.transact(command, request_id="retry-me")
        self.assertEqual([row.value for row in self.cluster.get_many([a, b])], ["after-a", "after-b"])

    def test_atomic_recovery_even_if_all_nodes_stop_before_publication(self):
        a = shard_key(self.cluster, 0)
        b = shard_key(self.cluster, 1)
        self.cluster.transact([Write(a, "old-a"), Write(b, "old-b")])
        with self.assertRaises(OutcomeUnknown):
            self.cluster.transact([Write(a, "new-a"), Write(b, "new-b")],
                                  request_id="both", crash_after_decision=True)
        for node in range(3):
            self.cluster.stop_node(node)
        for node in range(3):
            self.cluster.start_node(node)
        self.assertEqual(tuple(row.value for row in self.cluster.get_many([a, b])), ("new-a", "new-b"))

    def test_concurrent_readers_never_see_part_of_a_batch(self):
        a = shard_key(self.cluster, 0)
        b = shard_key(self.cluster, 1)
        self.cluster.transact([Write(a, "0"), Write(b, "0")])

        def writes():
            for value in range(1, 8):
                self.cluster.transact([Write(a, str(value)), Write(b, str(-value))])

        def reads():
            for _ in range(12):
                first, second = self.cluster.get_many((a, b))
                self.assertEqual(int(first.value) + int(second.value), 0)

        with ThreadPoolExecutor(max_workers=3) as pool:
            tasks = [pool.submit(writes), pool.submit(reads), pool.submit(reads)]
            for task in tasks:
                task.result()
        self.assertEqual([row.value for row in self.cluster.get_many((a, b))], ["7", "-7"])

    def test_invalid_batch_is_rejected_before_any_mutation(self):
        self.cluster.transact([Write("a", "before", (0, 1))])
        with self.assertRaisesRegex(ValueError, "coordinates"):
            self.cluster.transact([Write("a", "after"), Write("b", "unused", (1,))])
        with self.assertRaises(RowTooLargeError):
            self.cluster.transact([Write("a", "after"), Write("b", "\t" * 5000)])
        with self.assertRaises(ValueError):
            self.cluster.transact([Write("a", "one"), Write("a", None)])
        self.assertEqual(self.cluster.get_many(["a", "b"])[0].value, "before")
        self.assertIsNone(self.cluster.get_many(["b"])[0])

    def test_exact_top_k_matches_independent_full_scan_for_both_metrics(self):
        rng = random.Random(302)
        writes = [Write(f"v-{i:02}", str(i), (rng.randint(-5, 5), rng.randint(-5, 5))) for i in range(24)]
        self.cluster.transact([*writes, Write("duplicate", "same", writes[0].vector), Write("text", "plain")])
        self.cluster.transact([Write("v-05", None), Write("v-08", "changed", (1, 2))])
        records = tuple(record for record in self.cluster.scan() if record.vector is not None)
        self.assertEqual(len(records), 24)
        query = (1.0, 2.0)
        for metric in ("euclidean", "cosine"):
            def score(vector):
                x, y = vector
                if metric == "euclidean":
                    return math.sqrt((x - 1)**2 + (y - 2)**2)
                if x == y == 0:
                    return 1.0
                return 1 - (x + 2 * y) / (math.sqrt(5) * math.sqrt(x*x + y*y))

            for k in (1, 5, 100):
                actual = self.cluster.search(query, k, metric=metric)
                for hit in actual:
                    self.assertAlmostEqual(hit.distance, score(hit.record.vector), places=13)
                expected = {row.key for row in sorted(records, key=lambda row: (round(score(row.vector), 13), row.key))[:k]}
                self.assertEqual({hit.record.key for hit in actual}, expected)
        with self.assertRaisesRegex(ValueError, "nonzero"):
            self.cluster.search((0, 0), 2, metric="cosine")

    def test_ties_break_by_key_and_search_requires_available_shards(self):
        self.cluster.transact([Write("z", "identical", (1, 1)), Write("a", "identical", (1, 1))])
        self.assertEqual([hit.record.key for hit in self.cluster.search((1, 1), 2)], ["a", "z"])
        with TemporaryDirectory() as root, Cluster(root, replicas=1, dimension=2, processes=False) as cluster:
            cluster.transact([Write(shard_key(cluster, 0), "keep", (1, 2))])
            cluster.stop_node(0)
            self.assertIsNotNone(cluster.get_many([shard_key(cluster, 1)]))
            with self.assertRaisesRegex(Unavailable, "shard 0"):
                cluster.search((1, 2), 1)

    def test_fixed_layout_and_exclusive_directory(self):
        with self.assertRaisesRegex(RuntimeError, "in use"):
            Cluster(self.work.name, dimension=2, processes=False)
        self.cluster.close()
        with self.assertRaisesRegex(ValueError, "persisted cluster layout"):
            Cluster(self.work.name, dimension=3, processes=False)


class ProcessTests(unittest.TestCase):
    def test_three_live_processes_recover_from_real_process_termination(self):
        with TemporaryDirectory() as root, Cluster(root, dimension=2) as cluster:
            a, b = shard_key(cluster, 0), shard_key(cluster, 1)
            cluster.transact([Write(a, "x", (0, 1)), Write(b, "y", (1, 0))])
            leader = cluster.leader
            before = cluster.status()["nodes"]
            self.assertEqual(len({status["pid"] for status in before.values()}), 3)
            with self.assertRaises(OutcomeUnknown):
                cluster.transact([Write(a, "xx", (0, 2)), Write(b, "yy", (2, 0))],
                                 request_id="real-failover", crash_after_decision=True)
            self.assertNotIn(leader, cluster.status()["nodes"])
            self.assertEqual([row.value for row in cluster.get_many([a, b])], ["xx", "yy"])
            cluster.start_node(leader)
            self.assertEqual(len(cluster.search((0, 2), 2)), 2)
            after = cluster.status()["nodes"]
            self.assertNotEqual(before[leader]["pid"], after[leader]["pid"])
            self.assertEqual(len({status["applied"] for status in after.values()}), 1)


if __name__ == "__main__":
    unittest.main()
