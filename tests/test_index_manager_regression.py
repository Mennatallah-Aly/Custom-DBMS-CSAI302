from indexes.bplus_tree import BPlusTree
from indexes.lsm_tree import LSMTree
from indexes.index_manager import IndexManager


def test_insert_keeps_both_indexes_synchronized(tmp_path):
    bplus = BPlusTree()

    with LSMTree(tmp_path / "lsm") as lsm:
        manager = IndexManager(
            bplus_index=bplus,
            lsm_index=lsm,
            write_threshold=0.50,
        )

        # Insert 5 keys. The selected index should initially be LSM.
        for key in range(1, 6):
            assert manager.insert(key, f"value-{key}") == "lsm"

        # Perform 20 reads, crossing the selection threshold.
        for _ in range(20):
            value, index_type = manager.search(1)
            assert value == "value-1"

        # After enough reads, B+ Tree should be selected.
        value, index_type = manager.search(1)
        assert index_type == "bplus"
        assert value == "value-1"

        # Range search must also return all inserted records.
        results, index_type = manager.range_search(1, 5)
        assert index_type == "bplus"
        assert results == [
            (1, "value-1"),
            (2, "value-2"),
            (3, "value-3"),
            (4, "value-4"),
            (5, "value-5"),
        ]


