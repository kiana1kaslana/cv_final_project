"""Run two preregistered source-only robustness variants sequentially on one GPU."""
import json
import subprocess
import sys
import time
from pathlib import Path
from segmentation.utils import write_json, file_hash, load_checkpoint


ROOT = Path(__file__).resolve().parent
DATA = '/data/ground_cover/syntheworld'
STUDY = ROOT/'runs/robust_study_v2'
STUDY.mkdir(parents=True, exist_ok=True)


def run(command, log):
    with log.open('a',encoding='utf-8') as f:
        f.write('\nCOMMAND: '+json.dumps(command)+'\n'); f.flush()
        result = subprocess.run(command, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'Command failed ({result.returncode}); see {log}')


def main():
    summaries=[]
    for variant in ['robust_aug','robust_mixstyle']:
        output = ROOT/'runs'/('v2_'+variant)
        current = json.loads((output/'status.json').read_text()) if (output/'status.json').exists() else {}
        if current.get('status') != 'complete':
            write_json(STUDY/'status.json',{'status':'training','variant':variant,'updated_unix':time.time()})
            cmd = [sys.executable,'-u','train_robust.py','--data-root',DATA,'--output',str(output),
                   '--variant',variant,'--epochs','12','--workers','6','--validation-samples','384']
            if (output/'last.pt').exists():
                cmd.append('--resume')
            run(cmd,STUDY/(variant+'.log'))
        run([sys.executable,'plot_logs.py',str(output)],STUDY/(variant+'_plot.log'))
        state = load_checkpoint(output/'best.pt')
        summaries.append({'variant':variant,'best_selection_score':state['best_score'],
            'selected_finetuning_epoch':state['epoch'],'checkpoint':str((output/'best.pt').relative_to(ROOT)),
            'checkpoint_sha256':file_hash(output/'best.pt')})
    selected=max(summaries,key=lambda row:row['best_selection_score'])
    write_json(STUDY/'selection.json',{'candidates':summaries,'selected':selected,
        'basis':'fixed source-only clean/corruption validation; no official scores used',
        'official_test_access_not_used_for_training_or_selection':True})
    write_json(STUDY/'status.json',{'status':'full_validation','selected':selected})
    run([sys.executable,'evaluate.py','--checkpoint',selected['checkpoint'],'--data-root',DATA,
         '--output',str(STUDY/'full_validation'),'--examples','12'],STUDY/'full_validation.log')
    write_json(STUDY/'status.json',{'status':'complete','selected':selected,'completed_unix':time.time(),
        'next_step':'back up selected model, compare full validation and perform frozen official inference'})


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        write_json(STUDY/'status.json',{'status':'failed','error':str(exc),'updated_unix':time.time()})
        raise
