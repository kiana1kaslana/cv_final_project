"""Complement the large-lake prior with connected narrow water and soft shorelines."""
import numpy as np
from scipy import ndimage as ndi
from segmentation.hydro import expand_water,retain

def narrow_water(rgb,parts,original,level,min_core):
    pond,texture,spread,cool,earthy,G=parts
    # A smaller texture window preserves narrow interiors. Cast shadows are often
    # blue and almost black, so blue patches need enough light to be seeds.
    r,g,b=np.moveaxis(np.float32(rgb),2,0)
    R,B=[ndi.uniform_filter(a,size=9) for a in (r,b)]
    chroma=((G-R>5)|(B-R>6))&(G<145)
    grain=(r+g+b)/3
    sm=lambda x:ndi.uniform_filter(x,7)
    detail=np.sqrt(np.maximum(sm(grain*grain)-sm(grain)**2,0))
    good=(G>30)|((G>20)&(B-G<5))
    seed=chroma&good&(texture<=level)&(spread<level+5)
    candidate=(detail<level+1)&(G>20)&cool&(texture<level+3)&(G<123)
    channel=retain(candidate,seed,min_core,.12)
    # Include edges only when the pixels are contiguous with the detected body.
    return original | (ndi.maximum_filter(channel,5)&(texture<level+7))

def full_water(rgb,parts,gate,options):
    return narrow_water(rgb,parts,expand_water(parts,*gate),*options)
