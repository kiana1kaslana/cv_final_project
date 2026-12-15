import numpy as np
import pytest
from submission import rle_decode, rle_encode


def test_fortran_order_and_one_based_indices():
    mask = np.array([[1, 0, 1], [1, 0, 0]], dtype=np.uint8)
    assert rle_encode(mask) == "1 2 5 1"
    assert np.array_equal(rle_decode("1 2 5 1", (2, 3)), mask)


@pytest.mark.parametrize("mask", [np.zeros((2, 3)), np.ones((2, 3)), np.eye(4)])
def test_round_trip_empty_full_and_diagonal(mask):
    assert np.array_equal(rle_decode(rle_encode(mask), mask.shape), mask)


@pytest.mark.parametrize("encoded", ["0 1", "1", "1 9", "1 2 2 1", "1 0", "-2 2"])
def test_invalid_rle_is_rejected(encoded):
    with pytest.raises(ValueError):
        rle_decode(encoded, (2, 3))
