"""Select one operating point on VAL-only, then evaluate on separate image IDs."""
from probe_v4 import B,stats,FILENAMES,get,file_hash,write_json,Image,json,np
from segmentation.roof_gate import roof_regions,compose
from segmentation.canopy import canopy_signal,merge_canopy
from pathlib import Path
from score_val_roofs import VAL
import argparse
def evaluate(check=False):
    rows=json.loads((B/'points.json').read_text())
    tags=[''.join(a) for a in json.loads((B/'tree_point_labels.json').read_text())]
    assert [len(a) for a in tags]==[100]*4
    gate=json.loads((VAL/'roof_selection.json').read_text())['selected']['gate']
    target=B/('canopy_check.json' if check else 'canopy_selection.json')
    if check:
        frozen=json.loads((B/'canopy_selection.json').read_text())
        cuts=[frozen['cutoff']]
    else: cuts=[52,58,64,70,76,82]
    files=[B/'tree_point_labels.json',B/'points.json',Path('segmentation/canopy.py'),Path('choose_canopy.py')]
    h={str(f.as_posix()):file_hash(f) for f in files}
    if check and h!=frozen['files']: raise ValueError('Changed candidate')
    indices=[i for i in range(100) if (i%4==0)==check]
    data=[]
    for i in indices:
        name=FILENAMES[i]
        rgb=np.asarray(Image.open('.v3/val_only/'+name).convert('RGB'))
        base,small=get(i,0),get(i,1)
        roof=roof_regions(.5*(base[1]+small[1]),*gate)
        m=compose(base,roof)
        v=canopy_signal(rgb,base[3])
        for j in range(4):
            row=rows[100*j+i]
            assert row['file']==name and row['block']==j
            if tags[j][i]=='x': continue
            y,x=row['y'],row['x']
            data.append([int(tags[j][i]),m[y,x],v[y,x],(base[3,y,x]+small[3,y,x])/2])
    d=np.array(data)
    tree=d[:,0]==1
    eligible=(d[:,1]==0)|(d[:,1]==3)
    before=stats(d[:,1]==3,tree)
    soft={str(t):stats((d[:,3]>=t)&eligible,tree) for t in [.01,.05,.1,.2]} if not check else {}
    after={str(c):stats((d[:,2]<c)&eligible,tree) for c in cuts}
    cut=max(cuts,key=lambda c:after[str(c)]['dice'])
    result=dict(approximate_visual_proxy_only=True,fold='check' if check else 'dev',indices=indices,
                ignored=len(indices)*4-len(data),files=h,baseline=before,soft=soft,candidates=after,cutoff=cut,selected=after[str(cut)])
    write_json(target,result)
    print(before,after,cut)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--check',action='store_true')
    evaluate(a.parse_args().check)
