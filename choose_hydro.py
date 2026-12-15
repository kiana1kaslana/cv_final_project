"""Validate added lake recovery with synthetic source stress tests and VAL false-alarm checks."""
import argparse,json
import numpy as np
from PIL import Image
from pathlib import Path
from segmentation.utils import write_json,file_hash
from segmentation.hydro import water_parts,expand_water
from score_val_roofs import get,FILENAMES
from v5_water_probe import B,TEMP

def run(check):
    config=B/'water_selection.json'
    grid=[(sd,m,brown) for sd in [3,4,5] for m in [1400,4000] for brown in [False,True]]
    if check:grid=[tuple(json.loads(config.read_text())['winner']['gate'])]
    summary={'baseline':np.zeros(5,'int64'),**{g:np.zeros(5,'int64') for g in grid}}
    for source in [True,False]:
        for i in range(int(check),64 if source else 100,2):
            if source:
                with np.load(TEMP/f'{i}.npz') as data:
                    rgb,truth,p,q,orig=[data[k] for k in ['rgb','truth','p','q','original']]
                    p,q=p.astype('f'),q.astype('f')
            else:
                rgb=np.asarray(Image.open('.v3/val_only/'+FILENAMES[i]).convert('RGB'))
                a=get(i,0)
                orig=a.argmax(0)==2
                p,q=a[2],get(i,1)[2]
            parts=water_parts(rgb,p,q)
            for k in summary:
                pred=orig if k=='baseline' else expand_water(parts,*k)
                if source:
                    summary[k][:3]+=[(pred&truth).sum(),pred.sum(),truth.sum()]
                else:
                    summary[k][3:]+=[pred.sum(),pred.size]
    def result(k):
        tp,pp,pos,fp,px=summary[k].tolist()
        return dict(gate=k,stress_dice=round(2*tp/(pp+pos),5),VAL_predicted_pixels=fp,VAL_total_pixels=px,
                    VAL_rate=fp/px,counts=[tp,pp,pos])
    candidates=[result(k) for k in grid]
    base=result('baseline')
    # Select high stress Dice subject to a conservative visual-negative false-alarm bound.
    selected=candidates[0] if check else max((a for a in candidates if a['VAL_rate']<.0008),key=lambda a:a['stress_dice'])
    output=dict(split='check' if check else 'dev',parity=int(check),baseline=base,winner=selected,candidates=candidates,
                caveat='VAL has no reliable positive water labels. Its total predicted area is only a false-alarm proxy. Stress labels are synthetic.',
                hashes={f:file_hash(f) for f in ['v5_water_probe.py','choose_hydro.py','segmentation/hydro.py']})
    write_json(B/'water_check.json' if check else config,output)
    print('baseline',base,'chosen',selected)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    run(parser.parse_args().check)
