import threading

from integration.integrated_db import IntegratedDB


def test_concurrent_commits_keep_index_consistent(tmp_path):
    with IntegratedDB(tmp_path / "c") as idb:
        idb.create_table("item", ["owner", "n"], index_on=("owner",))

        def work(owner):
            for n in range(100):
                with idb.transaction() as tx:
                    tx.insert("item", ("shared", n))

        threads = [threading.Thread(target=work, args=(f"t{i}",)) for i in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert len(idb.query("item").filter("owner", "==", "shared").all()) == 400
