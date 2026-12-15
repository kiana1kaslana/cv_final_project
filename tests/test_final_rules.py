import numpy as np
from segmentation.outline import outline_mask,refine_roof
from segmentation.hydro import water_parts
from segmentation.channels import full_water

def test_roof_support_and_window():
    a=np.full((30,30),.86,dtype='f')
    core=np.zeros_like(a,bool)
    core[15,15]=True
    a[15,15]=1
    a[16,15]=.60
    out=refine_roof(a,core,.85,7)
    assert out.sum()==15*15-1
    assert not out[16,15]
    assert out[8,15] and not out[7,15]

def test_priority_and_size():
    shape=60,77
    rgb=np.zeros((*shape,3),dtype='uint8')
    p=np.zeros((4,*shape),dtype='f')
    r=np.zeros(shape,dtype='f')
    r[30,30]=1
    w=np.ones(shape,bool)
    m=outline_mask(rgb,p,r,r>.9,w,64,dict(tree=[26,0],roof=[.85,7]))
    assert m.shape==shape and m.dtype==np.uint8 and m[30,30]==1
    assert (m==2).sum()==m.size-1

def test_water_support():
    rgb=np.zeros((125,125,3),dtype='uint8')
    rgb[:]=[36,55,75]
    z=np.zeros(rgb.shape[:2],dtype='f')
    w=full_water(rgb,water_parts(rgb,z,z),[3,4000,True],[4,3000])
    assert w.all()
    rgb[:]=[5,10,15]
    assert not full_water(rgb,water_parts(rgb,z,z),[3,4000,True],[4,3000]).any()
