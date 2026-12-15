"""Validate one fixed TTA candidate; infer official images only if source-selected."""
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from segmentation.utils import write_json, file_hash

ROOT = Path(__file__).resolve().parent
STUDY = ROOT/'runs/tta_study_v2'
RUN = ROOT/'official_runs/robust_d4_v2'
CHECKPOINT = 'runs/v2_robust_aug/best.pt'


def status(stage, **kwargs):
    write_json(STUDY/'status.json', dict(stage=stage, updated_utc=datetime.now(timezone.utc).isoformat(), **kwargs))
    print(json.dumps(dict(stage=stage, **kwargs)), flush=True)


def main():
    STUDY.mkdir(parents=True, exist_ok=True)
    if (STUDY/'result.json').exists():
        raise RuntimeError('Refusing to repeat completed comparison')
    status('validating')
    timings={}
    with (STUDY/'execution.log').open('w') as log:
        def run(stage, arguments):
            status(stage)
            started=time.monotonic()
            command=[sys.executable]+arguments
            log.write(json.dumps(command)+'\n');log.flush()
            subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
            timings[stage]=time.monotonic()-started
        run('validation', ['evaluate_tta.py','--data-root','/data/ground_cover/syntheworld',
            '--checkpoint',CHECKPOINT,'--plan','analysis/improvement_v2/tta_plan.json','--output',str(STUDY)])
        result=json.loads((STUDY/'result.json').read_text())
        folders=[STUDY]
        if result['selected']=='d4':
            RUN.mkdir(parents=True, exist_ok=True)
            inputs=ROOT/'official_runs/official_test/inputs'
            images=sorted(inputs.glob('*.png'))
            if len(images)!=946:
                raise ValueError('Wrong official input count')
            sources=[CHECKPOINT,'predict.py','predict_d4.py','segmentation/tta.py',
                     'submission_reference.py','encode_prediction_archive.py','audit_official_predictions.py',
                     'analysis/improvement_v2/tta_plan.json','runs/tta_study_v2/result.json']
            plan=dict(created_utc=datetime.now(timezone.utc).isoformat(),
                checkpoint_sha256=result['checkpoint_sha256'],rle_order='C',tile=512,overlap=128,
                precision='FP32, TF32 disabled',tta='D4 probability average, eight fixed views',
                source_selection_only=True,source_sha256={p:file_hash(ROOT/p) for p in sources},
                inputs=[dict(file=p.name,sha256=file_hash(p)) for p in images],
                test_data_used_for_training=False,test_scores_used_for_checkpoint_selection=False)
            write_json(RUN/'frozen_plan.json',plan)
            run('inference',['predict_d4.py','--checkpoint',CHECKPOINT,'--input',str(inputs),
                '--output',str(RUN/'predictions'),'--tile','512','--overlap','128','--device','cuda'])
            run('encoding',['submission_reference.py','--predictions',str(RUN/'predictions'),
                '--output',str(RUN/'robust_d4_v2.csv'),'--order','C'])
            run('audit',['audit_official_predictions.py','--images',str(inputs),'--predictions',str(RUN/'predictions'),
                '--csv',str(RUN/'robust_d4_v2.csv'),'--plan',str(RUN/'frozen_plan.json'),'--output',str(RUN/'audit.json')])
            folders.append(RUN)
        write_json(STUDY/'execution.json',timings)
    status('packaging',selected=result['selected'])
    package=ROOT/'official_runs/robust_d4_v2.zip'
    with ZipFile(package,'w',ZIP_DEFLATED,compresslevel=6) as z:
        for folder in folders:
            for p in sorted(folder.rglob('*')):
                if p.is_file():
                    z.write(p,p.relative_to(ROOT))
    with ZipFile(package) as z:
        if z.testzip():
            raise ValueError('Backup archive failed CRC')
    status('ready_for_local_backup',selected=result['selected'],
        archive=dict(path=str(package),bytes=package.stat().st_size,sha256=file_hash(package)))


if __name__=='__main__':
    try:
        main()
    except Exception as e:
        status('failed',error=repr(e))
        raise
