"""Choose a small, conservative roof-presence filter using the VAL-only development split."""
import argparse
from pathlib import Path
import json
import numpy as np
from scipy import ndimage as ndi
from score_val_roofs import FILENAMES, VIEWS, VAL, get, fold, target, dice
from segmentation.roof_gate import roof_regions
from segmentation.utils import write_json, file_hash

def evaluate(i,group,grid):
    arrays=[get(i,k)[1] for k in group]
    p=sum(arrays)/len(group)
    truth=target(i,p.shape)
    count=truth.sum()
    scores={}
    for low in sorted({g[0] for g in grid}):
        labels,n=ndi.label(p>=low,structure=np.ones((3,3),dtype=np.uint8))
        a=np.bincount(labels.ravel(),minlength=n+1)
        b=np.bincount(labels[truth],minlength=n+1)
        for high in sorted({g[1] for g in grid if g[0]==low}):
            core=np.bincount(labels[p>=high],minlength=n+1)
            for lo,hi,m,r in grid:
                if lo!=low or hi!=high: continue
                keep=(core>=m)&(core>=a*r)
                keep[0]=False
                scores[(group,lo,hi,m,r)]=np.array([b[keep].sum(),a[keep].sum(),count])
    return scores

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--confirm',action='store_true')
    args=p.parse_args()
    groups=[(0,),(0,1),(0,2),(0,1,2),(0,1,2,3,4)]
    grid=[(lo,hi,m,r) for lo in [.55,.75,.9] for hi in [.95,.99] for m in [25,100] for r in [.05,.25]]
    report=VAL/'roof_selection.json'
    if args.confirm:
        selection=json.loads(report.read_text())['selected']
        groups=[tuple(selection['group'])]
        grid=[tuple(selection['gate'])]
    data={}
    for i in range(100):
        if fold(i)!=('check' if args.confirm else 'dev'): continue
        base=get(i,0)
        truth=target(i,base.shape[1:])
        mask=base.argmax(0)==1
        counts={('baseline',):np.array([(mask&truth).sum(),mask.sum(),truth.sum()])}
        for group in groups:
            counts.update(evaluate(i,group,grid))
        data[i]=counts
    def score(k):
        counts=np.stack([v[k] for v in data.values()])
        merged=counts.sum(0)
        item={'dice':dice(merged),'counts':merged.tolist()}
        if k!=('baseline',):
            item.update(group=list(k[0]),views=[VIEWS[j] for j in k[0]],gate=list(k[1:]))
            # Stability across single-image deletions guards against one dominant example.
            item['min_leave_one_out_dice']=min(dice(merged-row) for row in counts)
            item['criterion']=.5*(item['dice']+item['min_leave_one_out_dice'])
        return item
    baseline=score(('baseline',))
    ranking=sorted([score(k) for k in counts if k!=('baseline',)],key=lambda v:-v['criterion'])
    winner=ranking[0]
    if not args.confirm:
        eligible=[r for r in ranking if r['criterion']>=winner['criterion']-.008]
        winner=min(eligible,key=lambda r:(len(r['group']),-r['criterion']))
    result=dict(approximate_only=True,subset='check' if args.confirm else 'dev',image_count=len(data),
        annotated_positive_count=sum(int(v[('baseline',)][2]>0) for v in data.values()),indices=list(data),
        annotation_sha256=file_hash(VAL/'val_roofs.json'),baseline=baseline,selected=winner,
        candidates=ranking,official_test_data_used=False,weights_updated=False)
    write_json(VAL/('roof_check.json' if args.confirm else 'roof_selection.json'),result)
    print(json.dumps({k:v for k,v in result.items() if k in ['subset','image_count','annotated_positive_count','baseline','selected']}))
if __name__=='__main__': main()
