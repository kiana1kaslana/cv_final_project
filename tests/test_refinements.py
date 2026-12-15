import numpy as np
from segmentation.canopy import merge_canopy
from segmentation.hydro import water_mask

def test_canopy_preserves_water_and_roofs():
    x=np.zeros((40,40,3),np.uint8)+[35,53,42]
    p=np.zeros((4,40,40),np.float32)
    p[0]=.96;p[3]=.04
    p[:,0,:]=0;p[2,0,:]=1
    roof=np.zeros(x.shape[:2],bool)
    roof[4:10]=True
    out=merge_canopy(p,roof,x,64)
    assert np.all(out[0]==2) and np.all(out[4:10]==1)
    assert out[15,15]==3

def test_uniform_water_and_shadow():
    p=np.zeros((120,120),np.float32)
    x=np.zeros((120,120,3),np.uint8)
    for color,wanted in [([38,62,83],True),([10,20,31],False),([135,130,118],False)]:
        x[:]=color
        assert np.all(water_mask(x,p,p,[3,4000,True])==wanted)

def test_tiny_pond_false_positive():
    p=np.zeros((120,120),np.float32)
    p[10:16,10:16]=1
    x=np.zeros((120,120,3),np.uint8)+110
    assert not water_mask(x,p,p,[3,4000,True]).any()
