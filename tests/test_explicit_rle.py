import numpy as np
from encode_prediction_archive import encode, decode


def test_asymmetric_rectangle_distinguishes_orders():
    x=np.array([[1,0,0],[1,1,0]],dtype=np.uint8)
    assert encode(x,'C')=='1 1 4 2'
    assert encode(x,'F')=='1 2 4 1'
    for order in ('C','F'):
        assert np.array_equal(decode(encode(x,order),x.shape,order),x)


def test_empty_masks_use_non_null_official_reference_convention():
    for order in ('C','F'):
        assert encode(np.zeros((5,7),dtype=np.uint8),order)==' '
        assert not decode(' ',(5,7),order).any()
