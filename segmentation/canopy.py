"""Frozen RGB texture/colour prior to correct under-segmentation in dark forests."""
import numpy as np
from scipy.ndimage import uniform_filter
from segmentation.roof_gate import compose

def canopy_signal(rgb,p):
    """Local radiometry in 8-bit units. No per-dataset statistics."""
    r,g,b=np.moveaxis(np.asarray(rgb,dtype=np.float32),2,0)
    def box(a,size):return uniform_filter(a,size=size,mode='reflect')
    if g.shape!=p.shape:raise ValueError('Probability / RGB geometry mismatch')
    g25=box(g,25)
    std=np.sqrt(np.maximum(box(g*g,25)-g25*g25,0))
    chroma=box(g-r,7)
    # Start from neighborhood brightness and favor green over red.
    light=.5*g25+.5*box(g,7)
    cost=light-2*np.clip(chroma,-8,8)
    # Deep blue shadows and featureless dark surfaces are unreliable.
    cost+=np.clip(box(b-g,7),0,10)*1.5+np.clip(16-std,0,16)
    # The network's soft evidence can recover brighter crowns.
    return cost - 12*np.sqrt(np.clip(p,0,1))

def canopy_mask(rgb,p,cutoff):
    return canopy_signal(rgb,p)<cutoff

def merge_canopy(base,roof,rgb,cutoff):
    mask=compose(base,roof)
    mask[mask==3]=0
    mask[(mask==0)&canopy_mask(rgb,base[3],cutoff)]=3
    return mask
