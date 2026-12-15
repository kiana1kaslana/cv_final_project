"""Continue this project's scratch-trained model using source-only robustness.

Fixed clean/corruption validation chooses checkpoints. Official test images and
Kaggle scores are never inputs to this trainer or its selection rule.
"""
import argparse
import copy
import csv
import json
import math
import platform
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from segmentation.data import seed_worker
from segmentation.robustness import RobustDataset, STRESS_MODES, fixed_validation_rows, attach_mixstyle
from segmentation.model import build_model
from segmentation.utils import atomic_save, file_hash, load_checkpoint, seed_all, write_json
from train import run_epoch


def validation_score(results):
    clean = results['clean']['macro_dice']
    stress = float(np.mean([results[x]['macro_dice'] for x in STRESS_MODES if x != 'clean']))
    return {'clean_macro_dice': clean, 'stress_macro_dice': stress, 'selection_score': 0.5*(clean+stress)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', required=True)
    p.add_argument('--initial', default='runs/full_combined/best.pt')
    p.add_argument('--output', required=True)
    p.add_argument('--variant', choices=['robust_aug', 'robust_mixstyle'], required=True)
    p.add_argument('--epochs', type=int, default=12)
    p.add_argument('--lr', type=float, default=5e-5)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--validation-samples', type=int, default=384)
    p.add_argument('--max-train', type=int)
    p.add_argument('--size', type=int, default=512)
    p.add_argument('--seed', type=int, default=20261211)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--evaluate-only', action='store_true')
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    if min(args.epochs, args.batch_size, args.validation_samples) < 1 or args.size < 32:
        p.error('Invalid positive training/validation configuration')
    seed_all(args.seed)
    torch.set_num_threads(4)
    root, output = Path(args.data_root), Path(args.output)
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise ValueError('Choose a new run directory or resume this run')
    output.mkdir(parents=True, exist_ok=True)
    audit = json.loads((root/'audit.json').read_text())
    hashes = {s: file_hash(root/'manifests'/f'{s}.csv') for s in ('train', 'validation')}
    if audit['manifest_hashes'] != hashes:
        raise ValueError('Data audit does not match manifests')
    initial = load_checkpoint(args.initial)
    if initial['manifest_hashes'] != hashes:
        raise ValueError('Initial checkpoint comes from a different dataset split')
    initial_hash = file_hash(args.initial)
    config = copy.deepcopy(initial['config'])
    config.update(epochs=args.epochs, seed=args.seed, lr=args.lr, size=args.size,
                  batch_size=args.batch_size, workers=args.workers, max_train=args.max_train)
    config['robustness'] = {'variant': args.variant, 'validation_samples': args.validation_samples,
        'modes': list(STRESS_MODES), 'selection_rule': '0.5 clean Dice + 0.5 mean stressed Dice',
        'clean_regression_limit': 0.015, 'initial_checkpoint_sha256': initial_hash,
        'weights_origin': 'continued from our own scratch-trained checkpoint; no external pretrained weights',
        'source_only': True}
    prior = load_checkpoint(output/'last.pt') if args.resume else None
    if prior and (prior['config'] != config or prior['manifest_hashes'] != hashes):
        raise ValueError('Resume configuration/data changed')
    train_ds = RobustDataset(root, root/'manifests/train.csv', 'train', size=args.size,
                             robust_training=True, limit=args.max_train)
    validations = {}
    for mode in STRESS_MODES:
        ds = RobustDataset(root, root/'manifests/validation.csv', 'validation', size=args.size, stress=mode)
        ds.rows = fixed_validation_rows(ds.rows, args.validation_samples, args.seed)
        validations[mode] = ds
    val_ids = [r['id'] for r in validations['clean'].rows]
    if set(val_ids) & {r['id'] for r in train_ds.rows}:
        raise ValueError('Validation IDs overlap training IDs')
    write_json(output/'validation_ids.json', val_ids)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
        worker_init_fn=seed_worker, generator=generator, pin_memory=args.device.startswith('cuda'))
    val_loaders = {mode: DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
        worker_init_fn=seed_worker, pin_memory=args.device.startswith('cuda')) for mode, ds in validations.items()}
    device = torch.device(args.device)
    model = build_model(config['model']).to(device)
    model.load_state_dict((prior or initial)['model'])
    handles = attach_mixstyle(model) if args.variant == 'robust_mixstyle' else []
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=config['weight_decay'])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,
        lambda e: 0.1+0.9*0.5*(1+math.cos(math.pi*min(e,args.epochs)/args.epochs)))
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')
    def evaluate():
        return {mode: run_epoch(model, loader, device, config['boundary_weight']) for mode, loader in val_loaders.items()}
    if prior:
        baseline = json.loads((output/'baseline_validation.json').read_text())
        optimizer.load_state_dict(prior['optimizer']); scheduler.load_state_dict(prior['scheduler'])
        scaler.load_state_dict(prior['scaler'])
        random.setstate(prior['rng']['python']); np.random.set_state(prior['rng']['numpy'])
        torch.set_rng_state(prior['rng']['torch']); generator.set_state(prior['rng']['loader'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all(prior['rng']['cuda'])
        start, best = prior['epoch'], prior['best_score']
    else:
        baseline = evaluate()
        start, best = 0, validation_score(baseline)['selection_score']
        write_json(output/'baseline_validation.json', baseline)
        # Baseline remains an eligible candidate; failed fine-tuning cannot replace it.
        baseline_state = copy.deepcopy(initial)
        baseline_state.update(config=config, epoch=0, best_score=best,
            selection_metric='source_robustness_score', source_training_epoch=initial['epoch'])
        atomic_save(baseline_state, output/'best.pt')
    write_json(output/'config.json', config)
    write_json(output/'provenance.json', {'initial_checkpoint': str(args.initial), 'initial_sha256': initial_hash,
        'initial_training_epoch': initial['epoch'], 'manifest_hashes': hashes,
        'training_samples': len(train_ds), 'validation_samples': len(val_ids),
        'official_test_data_used': False, 'official_scores_used_for_selection': False,
        'python': platform.python_version(), 'torch': torch.__version__,
        'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        'source_sha256': {str(f): file_hash(f) for f in [Path('train_robust.py'),Path('segmentation/robustness.py'),Path('train.py'),Path('segmentation/model.py')]}})
    print(json.dumps({'stage':'baseline','variant':args.variant,**validation_score(baseline)}), flush=True)
    if args.evaluate_only:
        write_json(output/'status.json', {'status':'evaluation_complete','validation':validation_score(baseline)})
        return
    clean_floor = baseline['clean']['macro_dice'] - 0.015
    for epoch in range(start, args.epochs):
        began = time.perf_counter()
        lr = optimizer.param_groups[0]['lr']
        training = run_epoch(model, train_loader, device, config['boundary_weight'], optimizer, scaler)
        validation = evaluate()
        selection = validation_score(validation)
        improved = selection['selection_score'] > best and selection['clean_macro_dice'] >= clean_floor
        if improved:
            best = selection['selection_score']
        scheduler.step()
        entry = {'epoch':epoch+1,'seconds':time.perf_counter()-began,'lr':lr,'train':training,
            'validation':validation,**selection,'clean_floor':clean_floor,'selected':improved}
        state = {'model':model.state_dict(),'config':config,'epoch':epoch+1,'best_score':best,
            'selection_metric':'source_robustness_score','manifest_hashes':hashes,
            'initialization':'random_from_scratch','source_training_epoch':initial['epoch'],
            'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'scaler':scaler.state_dict(),
            'rng':{'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),
                'loader':generator.get_state(),'cuda':torch.cuda.get_rng_state_all() if device.type=='cuda' else None}}
        atomic_save(state,output/'last.pt')
        if improved:
            atomic_save(state,output/'best.pt')
        with (output/'epochs.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps(entry,allow_nan=False)+'\n')
        csv_path = output/'metrics.csv'
        fresh = not csv_path.exists()
        record = {'epoch':epoch+1,'lr':lr,'seconds':entry['seconds'],
            'train_loss':training['loss'],'val_loss':validation['clean']['loss'],
            'train_miou':training['miou'],'val_miou':validation['clean']['miou'],
            'train_accuracy':training['pixel_accuracy'],'val_accuracy':validation['clean']['pixel_accuracy'],
            'val_macro_dice':selection['clean_macro_dice'],
            'stress_macro_dice':selection['stress_macro_dice'],'selection_score':selection['selection_score']}
        with csv_path.open('a',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(record))
            if fresh:
                writer.writeheader()
            writer.writerow(record)
        write_json(output/'status.json',{'status':'complete' if epoch+1==args.epochs else 'in_progress',
            'completed_epochs':epoch+1,'planned_epochs':args.epochs,'best_score':best,**selection})
        print(json.dumps({k:v for k,v in entry.items() if k not in ('train','validation')}),flush=True)
    for handle in handles:
        handle.remove()


if __name__ == '__main__':
    main()
