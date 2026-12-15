"""Detect large homogeneous water surfaces. Fixed rules acting independently per image."""
import numpy as np
from scipy import ndimage as ndi

def retain(mask,core,n,ratio=.04):
    labels,num=ndi.label(mask,structure=np.ones((3,3),'B'))
    area=np.bincount(labels.ravel(),minlength=num+1)
    counts=np.bincount(labels[core],minlength=num+1)
    keep=(counts>=n)&(counts>=ratio*area)
    keep[0]=False
    return keep[labels]

def water_parts(rgb,p,q):
    # Keep confident model detections, including more varied small ponds.
    r,g,b=np.moveaxis(np.float32(rgb),2,0)
    if p.shape!=g.shape or q.shape!=g.shape: raise ValueError('geometry')
    box=ndi.uniform_filter
    R,G,B=[box(x,9) for x in (r,g,b)]
    lum=(r+g+b)/3
    texture=np.sqrt(np.maximum(box(lum*lum,13)-box(lum,13)**2,0))
    spread=np.sqrt(np.maximum(box(lum*lum,25)-box(lum,25)**2,0))
    confidence=.6*p+.4*q
    pond=retain(confidence>.36,(confidence>.77)&(G>25)&(texture<12),90)
    cool=((G-R>=3)|(B-R>=5))&(G<150)
    earthy=(G>=45)&(G<=115)&(R-G<=11)&(G-B>=12)
    return pond,texture,spread,cool,earthy,G

def expand_water(parts,sd,minimum,brown):
    pond,texture,spread,cool,earthy,G=parts
    color=cool|(earthy&brown)
    core=(texture<=sd)&(spread<sd+2)&(G>=26)&color
    region=(texture<=sd+2.5)&color&(G>=17)
    lake=retain(region,core,minimum,.14)
    return pond | (ndi.maximum_filter(lake,size=9)&(texture<=sd+10))

def water_mask(rgb,p,q,gate):
    return expand_water(water_parts(rgb,p,q),*gate)
