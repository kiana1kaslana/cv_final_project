"""Approximate roof validation, never reads competition test images or trains a model."""
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from segmentation.utils import write_json

VAL=Path('analysis/improvement_v3')
META=json.loads((VAL/'val_roofs.json').read_text())
HOLDOUT={20,36,72,95}
FILENAMES=[r['file'] for r in json.loads(Path('runs/v3_val_only/manifest.json').read_text())['images']]
assert len(FILENAMES)==100
VIEWS=['aug_512_rgb','aug_320_rgb','mix_512_rgb','aug_704_rgb','aug_512_gray']
def get(i,k):
    return np.load(Path('.v3/cache')/VIEWS[k]/(Path(FILENAMES[i]).stem+'.npy'),allow_pickle=False).astype(np.float32)

def target(i,shape):
    m=Image.new('L',(shape[1],shape[0]))
    d=ImageDraw.Draw(m)
    for xy in META['polygons'].get(str(i),[]):
        coords=[(int(x*shape[1]/100),int(y*shape[0]/100)) for x,y in zip(xy[::2],xy[1::2])]
        d.polygon(coords,fill=1)
    return np.asarray(m).astype(bool)

def fold(i):
    if i in META['ignore']: return 'ignore'
    if str(i) in META['polygons']: return 'check' if i in HOLDOUT else 'dev'
    return 'check' if i%3==0 else 'dev'

def dice(a):
    return float(2*a[0]/max(1,a[1]+a[2]))

def main():
    groups=[(0,),(1,),(2,),(3,),(4,),(0,1),(0,2),(0,3),(0,4),(0,1,2,3),(0,1,2,3,4)]
    thresholds=[0,.5,.7,.8,.9,.95,.98,.99]
    records={}
    for i in range(100):
        if fold(i)!='dev': continue
        arr=[get(i,k) for k in range(5)]
        mask=target(i,arr[0].shape[1:])
        for group in groups:
            p=sum(arr[k] for k in group)/len(group)
            b=p[1]; top=b>np.maximum(np.maximum(p[0],p[2]),p[3])
            for t in thresholds:
                pred=top&(b>=t)
                key=','.join(map(str,group))+'@'+str(t)
                a=records.setdefault(key,np.zeros(3,dtype=np.int64))
                a += [np.sum(pred&mask),np.sum(pred),np.sum(mask)]
    out={k:dict(dice=dice(a),counts=a.tolist()) for k,a in records.items()}
    write_json(VAL/'roof_development.json',out)
    for group in groups:
        s=','.join(map(str,group))+'@'
        print(s,[round(out[s+str(t)]['dice'],3) for t in thresholds])
if __name__=='__main__': main()
