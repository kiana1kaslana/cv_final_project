"""Wait for source-only model selection, then run one frozen official evaluation.

No Kaggle credentials, submissions, test-driven selection, or shutdown occur here.
This script prepares audited artifacts for a separately verified local backup.
"""
import hashlib
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from segmentation.utils import file_hash, load_checkpoint, atomic_save, write_json

ROOT=Path(__file__).resolve().parent
STUDY=ROOT/'runs/robust_study_v2'
RUN=ROOT/'official_runs/robust_selected_v2'


def status(stage, **fields):
    value=dict(stage=stage, updated_utc=datetime.now(timezone.utc).isoformat(), **fields)
    write_json(RUN/'status.json',value)
    print(json.dumps(value),flush=True)


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    if (RUN/'backup_manifest.json').exists():
        raise RuntimeError('Finished run already exists; refusing to overwrite')
    started=time.monotonic()
    status('waiting_for_source_selection')
    while True:
        state=json.loads((STUDY/'status.json').read_text())
        if state['status']=='failed':
            raise RuntimeError('Source study failed: '+str(state))
        if state['status']=='complete':
            break
        if time.monotonic()-started>24*3600:
            raise TimeoutError('Source study did not complete in 24 hours')
        time.sleep(30)
    selection=json.loads((STUDY/'selection.json').read_text())
    selected=selection['selected']
    checkpoint=ROOT/selected['checkpoint']
    if file_hash(checkpoint)!=selected['checkpoint_sha256']:
        raise ValueError('Selected checkpoint changed')
    inputs=ROOT/'official_runs/official_test/inputs'
    images=sorted(inputs.glob('*.png'))
    if len(images)!=946:
        raise ValueError('Expected exactly 946 official test images')
    source_files=[selected['checkpoint'],'predict.py','submission_reference.py',
                  'encode_prediction_archive.py','audit_official_predictions.py']
    plan=dict(created_utc=datetime.now(timezone.utc).isoformat(), selected=selected,
              source_selection_only=True, rle_order='C',
              encoding_basis='downloaded official reference + single frozen-mask diagnostic; see encoding_diagnostic_result.json',
              tile=512, overlap=128, flip=False, precision='FP32',
              source_sha256={p:file_hash(ROOT/p) for p in source_files},
              inputs=[{'file':p.name,'sha256':file_hash(p)} for p in images],
              test_data_used_for_training=False, test_scores_used_for_checkpoint_selection=False)
    write_json(RUN/'frozen_plan.json',plan)
    shutil.copyfile(STUDY/'selection.json',RUN/'selection.json')
    state=load_checkpoint(checkpoint)
    atomic_save({k:state[k] for k in ('model','config','epoch','manifest_hashes','initialization','source_training_epoch')},RUN/'selected_model.pt')
    predictions=RUN/'predictions'
    commands=[
        ('inference',[sys.executable,'predict.py','--checkpoint',str(checkpoint),'--input',str(inputs),
            '--output',str(predictions),'--tile','512','--overlap','128','--device','cuda']),
        ('encoding',[sys.executable,'submission_reference.py','--predictions',str(predictions),
            '--output',str(RUN/'robust_selected_v2.csv'),'--order','C']),
        ('audit',[sys.executable,'audit_official_predictions.py','--images',str(inputs),
            '--predictions',str(predictions),'--csv',str(RUN/'robust_selected_v2.csv'),
            '--plan',str(RUN/'frozen_plan.json'),'--output',str(RUN/'audit.json')])]
    timings={}
    with (RUN/'execution.log').open('w') as log:
        for stage,command in commands:
            status(stage,selected=selected)
            log.write(json.dumps(command)+'\n');log.flush()
            start=time.monotonic()
            subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
            timings[stage]=time.monotonic()-start
    write_json(RUN/'execution.json',dict(commands=commands,seconds=timings))
    status('packaging',selected=selected)
    outputs=[]
    for name,folders in [('robust_v2_predictions.zip',[RUN]),
                         ('robust_v2_training.zip',[STUDY,ROOT/'runs/v2_robust_aug',ROOT/'runs/v2_robust_mixstyle'])]:
        package=ROOT/'official_runs'/name
        with ZipFile(package,'w',ZIP_DEFLATED,compresslevel=6) as archive:
            for folder in folders:
                for p in sorted(folder.rglob('*')):
                    if p.is_file():
                        archive.write(p,p.relative_to(ROOT))
        with ZipFile(package) as archive:
            if archive.testzip() is not None:
                raise ValueError('Corrupted output archive')
        outputs.append(dict(path=str(package),bytes=package.stat().st_size,sha256=file_hash(package)))
    write_json(RUN/'backup_manifest.json',dict(archives=outputs,backup_verified_locally=False,
        selected=selected,submission_csv_sha256=file_hash(RUN/'robust_selected_v2.csv')))
    status('ready_for_local_backup',selected=selected,archives=outputs)


if __name__=='__main__':
    try:
        main()
    except Exception as error:
        RUN.mkdir(parents=True,exist_ok=True)
        status('failed',error=repr(error))
        raise
