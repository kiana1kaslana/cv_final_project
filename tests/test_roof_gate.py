import numpy as np
from segmentation.roof_gate import compose,roof_regions

def test_connected_support_and_isolated_false_positives():
    p=np.zeros((20,24),np.float32)
    p[1:9,1:9]=.92
    p[2:7,2:7]=1
    p[11:18,1:9]=.98
    p[11:12,1:9]=1
    p[10:12,18:21]=1
    out=roof_regions(p,.9,.99,5,.25)
    assert out[:9,:9].sum()==64 and not out[11:18,:9].any()
    assert out[10:12,18:21].all()

def test_other_classes_and_geometry():
    ids=np.array([[1,2,3,0],[2,3,1,0]],dtype='uint8')
    mask=compose(np.eye(4)[ids].transpose(2,0,1),np.array([[0,0,0,1],[0,0,1,0]],dtype=bool))
    np.testing.assert_array_equal(mask,[[0,2,3,1],[2,3,1,0]])
