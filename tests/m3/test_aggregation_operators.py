import pytest

from query.operators import vectorized_sum, vectorized_sum_product


def test_vectorized_sum_basic():
    rows = [(10,), (20,), (30,)]
    assert vectorized_sum(rows, 0) == 60


def test_vectorized_sum_with_none():
    rows = [(10,), (None,), (30,)]
    assert vectorized_sum(rows, 0) == 40


def test_vectorized_sum_empty():
    assert vectorized_sum([], 0) == 0


def test_vectorized_sum_all_none():
    assert vectorized_sum([(None,), (None,)], 0) == 0


def test_vectorized_sum_multiple_batches():
    rows = [(i,) for i in range(1, 11)]
    assert vectorized_sum(rows, 0, batch_size=3) == 55


def test_vectorized_sum_invalid_column():
    with pytest.raises(ValueError):
        vectorized_sum([(10,)], -1)


def test_vectorized_sum_invalid_batch_size():
    with pytest.raises(ValueError):
        vectorized_sum([(10,)], 0, batch_size=0)


def test_vectorized_sum_product_basic():
    rows = [
        (100, 0.10),
        (200, 0.20),
        (300, 0.05),
    ]
    assert vectorized_sum_product(rows, 0, 1) == pytest.approx(65)


def test_vectorized_sum_product_with_none():
    rows = [
        (100, 0.10),
        (None, 0.20),
        (300, None),
        (200, 0.05),
    ]
    assert vectorized_sum_product(rows, 0, 1) == pytest.approx(20)


def test_vectorized_sum_product_empty():
    assert vectorized_sum_product([], 0, 1) == 0


def test_vectorized_sum_product_multiple_batches():
    rows = [(i, 2) for i in range(1, 11)]
    assert vectorized_sum_product(rows, 0, 1, batch_size=3) == 110


def test_vectorized_sum_product_invalid_column():
    with pytest.raises(ValueError):
        vectorized_sum_product([(10, 0.1)], -1, 1)


def test_vectorized_sum_product_invalid_batch_size():
    with pytest.raises(ValueError):
        vectorized_sum_product([(10, 0.1)], 0, 1, batch_size=0)
