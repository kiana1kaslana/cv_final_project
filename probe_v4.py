"""Image-disjoint visual checks only. Never import these labels into training."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from score_val_roofs import get,FILENAMES,VIEWS
from segmentation.utils import file_hash,write_json
B=Path('analysis/improvement_v4')
def prepare():
    raw=json.loads((B/'points.json').read_text())
    ann=[''.join(a) for a in json.loads((B/'tree_point_labels.json').read_text())]
    assert [len(a) for a in ann]==[100]*4
    a=[]
    for i,name in enumerate(FILENAMES):
        rgb=np.array(Image.open('.v3/val_only/'+name).convert('RGB')).astype(float)
        maps=[get(i,k) for k in range(len(VIEWS))]
        for j in range(4):
            r=raw[100*j+i]
            assert r['file']==name
            y,x=r['y'],r['x']
            if ann[j][i]=='x': continue
            red,green,blue=rgb[y,x]
            a.append([i,int(ann[j][i]),red,green,blue,green-red,green-blue,
                      rgb[y-12:y+13,x-12:x+13,1].std(),rgb[y-12:y+13,x-12:x+13,1].mean(),
                      np.argmax(maps[0][:,y,x]),*[m[3,y,x] for m in maps]])
    np.save('.v3/point_stats.npy',np.array(a))
def stats(positive,tree):
    tp=int((positive & tree).sum()); fp=int((positive & ~tree).sum()); fn=int((~positive&tree).sum())
    return dict(dice=round(2*tp/max(1,2*tp+fp+fn),5),tp=tp,fp=fp,fn=fn,n=len(tree))
def probe():
    d=np.load('.v3/point_stats.npy')
    d=d[d[:,0]%4!=0]; tree=d[:,1]==1
    print('dev',stats(d[:,9]==3,tree))
    for t in [True,False]:
        print(t,'r g b g-r g-b std mean pred 512 320 mix 704 gray',np.round(np.percentile(d[t==tree,2:],[10,25,50,75,90],axis=0),2))
    for k in [0,1,2,3,4,[0,1],[0,3],[0,1,3],[0,1,4]]:
        p=d[:,10:][:,np.atleast_1d(k)].mean(1)
        print(k, [stats(p>=v,tree)['dice'] for v in [.01,.05,.1,.15,.2,.3,.4,.5,.6]])
if __name__=='__main__':
    prepare()
    probe()
