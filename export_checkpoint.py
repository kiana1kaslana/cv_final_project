"""Export a small inference checkpoint without changing any model tensor."""
import argparse
from pathlib import Path
import torch
from segmentation.utils import load_checkpoint, file_hash, atomic_save


def export(source, destination):
    source,destination=Path(source),Path(destination)
    if source.resolve()==destination.resolve() or destination.exists():
        raise ValueError('Use a new destination; preserve the full training checkpoint')
    state=load_checkpoint(source)
    compact={key:state[key] for key in ('model','config','epoch','best_score','selection_metric',
                                       'manifest_hashes','initialization')}
    compact.update({'purpose':'inference_only_not_for_training_resume',
                    'full_checkpoint_sha256':file_hash(source)})
    destination.parent.mkdir(parents=True,exist_ok=True)
    atomic_save(compact,destination)
    check=torch.load(destination,map_location='cpu',weights_only=True)
    if set(check['model'])!=set(state['model']) or any(not torch.equal(check['model'][k],v) for k,v in state['model'].items()):
        raise RuntimeError('Exported model tensors differ from source')
    return {'bytes':destination.stat().st_size,'sha256':file_hash(destination),
            'source_checkpoint_sha256':compact['full_checkpoint_sha256']}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();print(export(args.checkpoint,args.output))
