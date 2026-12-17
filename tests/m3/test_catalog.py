
import pytest

from query.catalog import Catalog


class FakeStorage:
    columns = ("id", "name", "age")

    def __len__(self):
        return 3


def test_register_and_get_table():
    catalog = Catalog()
    storage = FakeStorage()

    catalog.register_table("students", storage)

    table = catalog.get_table("students")

    assert table.name == "students"
    assert table.columns == ("id", "name", "age")
    assert table.row_count == 3
    assert table.storage is storage


def test_register_duplicate_table():
    catalog = Catalog()
    catalog.register_table("students", FakeStorage())

    with pytest.raises(ValueError):
        catalog.register_table("students", FakeStorage())


def test_get_unknown_table():
    catalog = Catalog()

    with pytest.raises(KeyError):
        catalog.get_table("unknown")


def test_unregister_table():
    catalog = Catalog()
    catalog.register_table("students", FakeStorage())

    catalog.unregister_table("students")

    assert not catalog.has_table("students")


def test_list_tables():
    catalog = Catalog()
    catalog.register_table("students", FakeStorage())
    catalog.register_table("courses", FakeStorage())

    assert catalog.list_tables() == ["courses", "students"]


def test_reject_storage_without_schema():
    catalog = Catalog()

    with pytest.raises(ValueError):
        catalog.register_table("invalid", object())
