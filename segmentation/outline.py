"""Make smooth tree decisions locally edge-aware. Recover missed roof margins."""
import numpy as np
from scipy.ndimage import uniform_filter as box, maximum_filter
from segmentation.canopy import canopy_signal

def canopy_outline(rgb,p,cut,shadow_level,strength):
    base=canopy_signal(rgb,p)
    r,g,b=np.moveaxis(np.float32(rgb),2,0)
    G=box(g,5)
    # Local gradients and green-minus-red at full resolution separate gaps from crowns.
    edge=np.clip(2*(box(r-g,5)-box(r-g,19))+.5*(G-box(g,23)),-16,16)
    hue=np.clip(box(g-r,5),-6,6)
    correct=base+strength*(edge-1.4*hue+4)
    # Dark blue, low contrast patches adjoining open land are likely cast shadows.
    near=box(np.float32(base>=cut),55)
    shade=(box(g-b,5)<.5)&(G<shadow_level)&(near>.12)
    return (correct<cut)&~shade

def refine_roof(score,core,low,radius):
    if radius==0:return core
    return (score>=low)&maximum_filter(core,size=1+radius*2)

def outline_mask(rgb,base,roof_score,core,water,cut,settings):
    m=canopy_outline(rgb,base[3],cut,*settings['tree']).astype('uint8')*3
    m[water]=2
    m[refine_roof(roof_score,core,*settings['roof'])]=1
    return m
