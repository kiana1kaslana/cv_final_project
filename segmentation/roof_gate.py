"""Keep roof regions supported by a contiguous high-confidence core."""
import numpy as np
from scipy import ndimage as ndi

def roof_regions(p, low, high, minimum, core_fraction):
    """Hysteresis: expand supported cores to their connected lower-confidence outline."""
    if not (0 < low <= high <= 1 and 0 <= core_fraction <= 1 and minimum >= 1):
        raise ValueError('Invalid roof gate')
    labels,n=ndi.label(p>=low,structure=np.ones((3,3),dtype=np.uint8))
    area=np.bincount(labels.ravel(),minlength=n+1)
    core=np.bincount(labels[p>=high],minlength=n+1)
    keep=(core>=minimum)&(core>=core_fraction*area)
    keep[0]=False
    return keep[labels]

def compose(base, roof):
    """Replace only building decisions. Keep the other predictions of the reference."""
    if base.shape[0]!=4 or base.shape[1:]!=roof.shape:
        raise ValueError('Inconsistent probability / mask geometry')
    out=np.argmax(base,axis=0).astype(np.uint8)
    out[out==1]=0
    out[roof]=1
    return out
