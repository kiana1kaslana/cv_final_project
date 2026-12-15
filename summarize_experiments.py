"""Generate tables from completed real experiment records, never placeholder scores."""
import argparse
import csv
import json
from pathlib import Path
from segmentation.utils import write_json

VARIANTS=['baseline','context','boundary','combined']

def collect(root,prefix):
    rows=[]
    protocols=[]
    manifests=[]
    for name in VARIANTS:
        run=root/f'{prefix}_{name}'
        state=json.loads((run/'status.json').read_text())
        if state['status']!='complete':
            raise ValueError(f'Run is not complete: {run}')
        evaluation=json.loads((run/'evaluation/metrics.json').read_text())
        env=json.loads((run/'environment.json').read_text())
        config=json.loads((run/'config.json').read_text())
        protocol=json.loads(json.dumps(config))
        protocol['model'].pop('context',None)
        protocol['model'].pop('boundary',None)
        protocols.append(protocol)
        manifests.append(json.loads((run/'data_audit.json').read_text())['manifest_hashes'])
        epochs=[json.loads(line) for line in (run/'epochs.jsonl').read_text().splitlines()]
        if len(epochs)!=state['planned_epochs']:
            raise ValueError(f'Epoch logs incomplete: {run}')
        if [e['epoch'] for e in epochs] != list(range(1,len(epochs)+1)):
            raise ValueError(f'Epoch sequence is incomplete: {run}')
        if evaluation['resolution']!=config['size'] or evaluation['samples']!=env['validation_samples']:
            raise ValueError(f'Evaluation does not match the training protocol: {run}')
        row={'variant':name,'parameters':env['parameters'],'epochs':len(epochs),
             'training_samples':env['training_samples'],'validation_samples':env['validation_samples'],
             'best_epoch':evaluation['checkpoint_epoch'],'macro_dice':evaluation['macro_dice'],
             'resolution':evaluation['resolution'],'seed':config['seed'],
             'miou':evaluation['miou'],'pixel_accuracy':evaluation['pixel_accuracy'],
             'boundary_f1':evaluation.get('boundary_f1'),
             'training_validation_seconds':sum(e['seconds'] for e in epochs)}
        for category,metrics in evaluation['per_class'].items():
            row[f'{category}_dice']=metrics['dice']
            row[f'{category}_iou']=metrics['iou']
        rows.append(row)
    # All comparisons must have the same data size, epochs, and evaluation resolution.
    for field in ['training_samples','validation_samples','epochs']:
        if len({r[field] for r in rows})!=1:
            raise ValueError(f'Incomparable runs: {field}')
    if any(p!=protocols[0] for p in protocols[1:]):
        raise ValueError('Training protocols differ beyond the two ablated model switches')
    if any(m!=manifests[0] for m in manifests[1:]):
        raise ValueError('Data manifest hashes differ across experiments')
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',default='runs')
    p.add_argument('--prefix',choices=['pilot','full'],default='pilot')
    p.add_argument('--output',default='analysis')
    a=p.parse_args(); rows=collect(Path(a.runs),a.prefix)
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    write_json(out/f'{a.prefix}_results.json',{'scope':a.prefix,'official_kaggle_score':False,'results':rows})
    with (out/f'{a.prefix}_results.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    header=r'Variant & Dice & mIoU & Water Dice & BF1 \\'
    lines=[r'\begin{table}[t]',r'\centering',r'\small',r'\begin{tabular}{lrrrr}',r'\toprule',header,r'\midrule']
    for r in rows:
        vals=[r[k]*100 for k in ['macro_dice','miou','water_dice','boundary_f1']]
        lines.append(r['variant'].capitalize()+' & '+' & '.join(f'{x:.2f}' for x in vals)+r' \\')
    lines.extend([r'\bottomrule',r'\end{tabular}',r'\caption{'+('Pilot' if a.prefix=='pilot' else 'Full-data')+
                  r' synthetic-validation results (\%). BF1 uses a two-pixel tolerance. Each row evaluates its best validation-Dice checkpoint.}',
                  r'\label{tab:'+a.prefix+r'}',r'\end{table}'])
    (out/f'{a.prefix}_table.tex').write_text('\n'.join(lines)+'\n')
    print(json.dumps(rows,indent=2))

if __name__=='__main__':
    main()
