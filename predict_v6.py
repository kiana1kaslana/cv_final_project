"""Frozen water, canopy and roof refinement with two D4 views, then exact C-order encoding and audit."""
import argparse
import json
from datetime import datetime,timezone
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from PIL import Image
import torch
from segmentation.hydro import water_parts
from segmentation.channels import full_water
from segmentation.outline import outline_mask
from segmentation.canopy import merge_canopy
from segmentation.roof_gate import roof_regions
from segmentation.utils import file_hash,write_json,colorize
from v3_views import view,model_for,MODELS
from submission_reference import make_submission

BASE=Path('analysis/improvement_v3')
ROOT=Path('official_runs/edges_v6')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--images',type=Path,default=Path('official_evaluation/inputs'))
    p.add_argument('--chunk',type=int,default=2)
    args=p.parse_args()
    torch.set_num_threads(2)
    device=torch.device('cuda')
    run=ROOT
    run.mkdir(parents=True,exist_ok=True)
    if (run/'audit.json').exists(): raise ValueError('Run already completed')
    selection=json.loads((BASE/'roof_selection.json').read_text())
    check=json.loads((BASE/'roof_check.json').read_text())
    gate=selection['selected']['gate']
    views=selection['selected']['views']
    if views!=check['selected']['views'] or gate!=check['selected']['gate'] or views[0]!='aug_512_rgb':
        raise ValueError('Frozen development winner and validation candidate differ')
    if set(selection['indices']) & set(check['indices']) or check['selected']['dice']<=check['baseline']['dice']:
        raise ValueError('Invalid VAL separation or candidate did not improve check set')
    if selection['annotation_sha256']!=file_hash(BASE/'val_roofs.json'):
        raise ValueError('Annotations changed')
    B=Path('analysis/improvement_v4')
    meta=[B/'canopy_selection.json',B/'canopy_check.json']
    dev,held=[json.loads(f.read_text()) for f in meta]
    cutoff=dev['cutoff']
    if held['cutoff']!=cutoff or set(dev['indices'])&set(held['indices']) or held['selected']['dice']<=held['baseline']['dice']:
        raise ValueError('Frozen rule failed validation')
    if dev['files']!=held['files'] or any(file_hash(f)!=h for f,h in dev['files'].items()):
        raise ValueError('Changed canopy inputs')
    W=Path('analysis/improvement_v5')
    waters=[W/'water_selection.json',W/'water_check.json']
    selection_w,confirm_w=[json.loads(f.read_text()) for f in waters]
    wg=selection_w['winner']['gate']
    if wg!=confirm_w['winner']['gate'] or selection_w['parity']==confirm_w['parity']:
        raise ValueError('Invalid water selection')
    if any(file_hash(f)!=h for f,h in confirm_w['hashes'].items()) or confirm_w['winner']['stress_dice']<=confirm_w['baseline']['stress_dice']:
        raise ValueError('Water rule failed')
    meta+=waters+[W/'water_stress_manifest.json']
    D=Path('analysis/improvement_v6')
    extra=[D/(s+'.json') for s in ['outline_selection','outline_check','channel_selection','channel_check']]
    dev_o,val_o,dev_w,val_w=[json.loads(f.read_text()) for f in extra]
    settings=dev_o['settings']
    options=dev_w['selected']['options']
    if val_o['settings']!=settings or val_w['selected']['options']!=options or val_w['selected']['channels']<=val_w['baseline']['channels']:
        raise ValueError('Inconsistent validation')
    if val_o['trees'][-1]['dice']<val_o['trees'][0]['dice'] or val_o['buildings'][-1]['dice']<val_o['buildings'][0]['dice']:
        raise ValueError('Outline regression')
    for f,h in {**val_o['sources'],**val_w['hashes']}.items():
        if file_hash(f)!=h:raise ValueError('Changed rule')
    meta+=extra
    ref=json.loads(Path('official_runs/robust_d4_v2/frozen_plan.json').read_text())
    files=sorted(args.images.glob('*.png'))
    hashes=[{'file':f.name,'sha256':file_hash(f)} for f in files]
    if len(files)!=946 or hashes!=ref['inputs']: raise ValueError('Unexpected official input files')
    val=json.loads(Path('runs/v3_val_only/manifest.json').read_text())['images']
    for key in ['file','sha256']:
        if {x[key] for x in val}&{x[key] for x in hashes}: raise ValueError('VAL / test overlap')
    sources=['predict_v6.py','predict_v5.py']+list(val_o['sources'])+list(val_w['hashes'])+list(confirm_w['hashes'])+list(dev['files'])+[f.as_posix() for f in meta]+['probe_v4.py','v4_point_sheets.py','predict_v4.py','predict.py','v3_views.py','score_val_roofs.py','choose_roof_gate.py',
        'segmentation/tta.py','segmentation/roof_gate.py','segmentation/model.py','segmentation/utils.py',
        'submission_reference.py','encode_prediction_archive.py','audit_official_predictions.py',
        'runs/v3_val_only/manifest.json','analysis/improvement_v3/roof_selection.json',
        'analysis/improvement_v3/roof_check.json','analysis/improvement_v3/val_roofs.json']
    sources+=[MODELS[view_key.split('_')[0]][0] for view_key in views]
    plan={'outline_settings':settings,'channel_options':options,'water_gate':wg,'water_validation':'Held-out synthetic lake simulations + VAL-only false-alarm check','canopy_cutoff':cutoff,'views':views,'gate':gate,'inputs':hashes,'precision':'CUDA autocast FP16, FP32 probability averaging',
          'chunk':args.chunk,'tile':512,'overlap':128,'rle_order':'C','D4':True,
          'checkpoint_sha256':MODELS['aug'][1],'test_used_for_training_or_selection':False,
          'validation':'Visual roof and sparse canopy proxies in VAL-only images. No training, pseudo-labels or official test statistics.',
          'source_sha256':{s:file_hash(s) for s in sources}}
    path=run/'frozen_plan.json'
    if path.exists():
        prior=json.loads(path.read_text())
        prior.pop('created_utc')
        if prior!=plan: raise ValueError('Cannot resume changed plan')
    else:
        write_json(path,dict(plan,created_utc=datetime.now(timezone.utc).isoformat()))
    model={key:model_for(key,device) for key in {v.split('_')[0] for v in views}}
    pred=run/'predictions'
    (pred/'masks').mkdir(exist_ok=True,parents=True)
    records=[]
    start=time.monotonic()
    def status(stage,**info):
        record=dict(stage=stage,elapsed=round(time.monotonic()-start,2),**info)
        write_json(run/'status.json',record)
        print(json.dumps(record),flush=True)
    status('predict',done=0)
    for i,f in enumerate(files):
        dest=pred/'masks'/(f.name+'.png')
        if not dest.exists():
            with Image.open(f) as im:
                rgb=np.array(im.convert('RGB'))
                predictions=[]
                for key in views:
                    name,size,mode=key.split('_')
                    predictions.append(view(model[name],im,device,int(size),args.chunk,mode).cpu().numpy())
            score=sum(p[1] for p in predictions)/len(predictions)
            water=full_water(rgb,water_parts(rgb,predictions[0][2],predictions[1][2]),wg,options)
            mask=outline_mask(rgb,predictions[0],score,roof_regions(score,*gate),water,cutoff,settings)
            temp=dest.with_suffix('.tmp')
            Image.fromarray(mask).save(temp,format='PNG')
            temp.replace(dest)
        else:
            with Image.open(dest) as im: mask=np.array(im)
        records.append(dict(input=f.name,mask=dest.relative_to(pred).as_posix(),shape=list(mask.shape),values=np.unique(mask).tolist()))
        if (i+1)%50==0: status('predict',done=i+1)
    write_json(pred/'prediction_manifest.json',{'files':records,'class_map':['other','buildings','water','trees']})
    status('encoding',done=len(records))
    csv=run/'edges_v6.csv'
    make_submission(pred,csv,'C')
    status('audit',done=len(records))
    subprocess.run([sys.executable,'audit_official_predictions.py','--images',str(args.images),'--predictions',str(pred),
        '--csv',str(csv),'--plan',str(path),'--output',str(run/'audit.json')],check=True)
    status('complete',done=len(records),csv_sha256=file_hash(csv))

if __name__=='__main__': main()
