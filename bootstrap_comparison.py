"""Paired image-bootstrap intervals for fixed, completed validation checkpoints."""
import argparse
import json
from pathlib import Path
import numpy as np
from segmentation.utils import file_hash, write_json
from summarize_experiments import collect, VARIANTS


def macro_dice(matrices):
    matrix=np.asarray(matrices,dtype=np.float64)
    denominator=matrix.sum(axis=-1)+matrix.sum(axis=-2)
    present=denominator>0
    scores=np.divide(2*np.diagonal(matrix,axis1=-2,axis2=-1),denominator,
                     out=np.zeros_like(denominator),where=present)
    if np.any(present.sum(axis=-1)==0):
        raise ValueError('A resample contains no valid pixels')
    return scores.sum(axis=-1)/present.sum(axis=-1)


def paired_intervals(confusions, draws=2000, seed=2027):
    if 'baseline' not in confusions or draws<2:
        raise ValueError('Require a baseline and at least two bootstrap draws')
    n=len(confusions['baseline'])
    if n<1:
        raise ValueError('No validation images')
    arrays={}
    for name,value in confusions.items():
        array=np.asarray(value)
        if array.shape!=(n,4,4) or not np.issubdtype(array.dtype,np.integer) or np.any(array<0):
            raise ValueError('Require aligned, nonnegative integer N x 4 x 4 confusion matrices')
        arrays[name]=array
    observed={name:float(macro_dice(value.sum(0))) for name,value in arrays.items()}
    sampled={name:[] for name in arrays}
    rng=np.random.default_rng(seed)
    for start in range(0,draws,100):
        # Identical image multiplicities for every model preserve the paired design.
        weights=rng.multinomial(n,np.full(n,1/n),size=min(100,draws-start)).astype(np.float64)
        for name,value in arrays.items():
            totals=(weights@value.reshape(n,16).astype(np.float64)).reshape(-1,4,4)
            sampled[name].append(macro_dice(totals))
    sampled={name:np.concatenate(value) for name,value in sampled.items()}
    comparisons={}
    for name in arrays:
        difference=100*(sampled[name]-sampled['baseline'])
        comparisons[name]={'difference_from_baseline_pp':100*(observed[name]-observed['baseline']),
                           'percentile_95_interval_pp':np.quantile(difference,[.025,.975]).tolist()}
    return {'draws':draws,'seed':seed,'resampling_unit':'validation image',
            'paired':True,'samples':n,'metric':'global-pixel macro Dice',
            'observed_scores':observed,'comparisons':comparisons,
            'interpretation':'Conditional descriptive intervals for these fixed checkpoints. '
              'They do not account for training-seed or checkpoint-selection uncertainty, '
              'correlation between related scenes, or transfer to a different domain.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,default=Path('runs'))
    parser.add_argument('--output',type=Path,default=Path('analysis/paired_bootstrap.json'))
    parser.add_argument('--draws',type=int,default=2000)
    args=parser.parse_args()
    collect(args.runs,'full')
    arrays={};hashes={};reference_ids=None
    for name in VARIANTS:
        run=args.runs/f'full_{name}'
        evaluation=json.loads((run/'evaluation/metrics.json').read_text())
        diagnosis=json.loads((run/'diagnostics/diagnostics.json').read_text())
        digest=file_hash(run/'best.pt')
        if digest!=evaluation['checkpoint_sha256'] or digest!=diagnosis['checkpoint_sha256']:
            raise ValueError(f'Checkpoint identity mismatch: {name}')
        with np.load(run/'diagnostics/confusions.npz',allow_pickle=False) as data:
            ids=data['ids'];matrix=data['matrices']
        if len(ids)!=evaluation['samples'] or len(set(ids.tolist()))!=len(ids):
            raise ValueError(f'Invalid image IDs: {name}')
        if reference_ids is None:
            reference_ids=ids
        elif not np.array_equal(ids,reference_ids):
            raise ValueError('Paired comparison requires exactly aligned validation image IDs')
        if not np.array_equal(matrix.sum(0),np.asarray(evaluation['confusion_matrix'])):
            raise ValueError(f'Per-image matrices differ from the recorded global evaluation: {name}')
        arrays[name]=matrix;hashes[name]=digest
    result=paired_intervals(arrays,args.draws)
    result.update({'checkpoint_sha256':hashes,'source_sha256':file_hash(__file__),
                   'official_kaggle_score':False})
    write_json(args.output,result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
