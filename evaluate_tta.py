"""One fixed source-only D4 versus identity inference comparison; no fitting."""
import argparse
import json
import time
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from segmentation.metrics import SegmentationMetrics
from segmentation.model import build_model
from segmentation.robustness import RobustDataset, STRESS_MODES, fixed_validation_rows
from segmentation.tta import probabilities
from segmentation.utils import file_hash, load_checkpoint, seed_all, write_json
from train_robust import validation_score


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--plan', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    plan = json.loads(Path(args.plan).read_text())
    if file_hash(args.checkpoint) != plan['checkpoint_sha256']:
        raise ValueError('Frozen checkpoint changed')
    out, root = Path(args.output), Path(args.data_root)
    out.mkdir(parents=True, exist_ok=True)
    if (out/'result.json').exists():
        raise ValueError('Comparison already completed')
    seed_all(plan['seed']); torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    state = load_checkpoint(args.checkpoint)
    if file_hash(root/'manifests/validation.csv') != state['manifest_hashes']['validation']:
        raise ValueError('Validation manifest changed')
    model = build_model(state['config']['model']).cuda().eval()
    model.load_state_dict(state['model'])
    result = {'identity': {}, 'd4': {}}
    start = time.monotonic()
    with torch.inference_mode():
        for mode in STRESS_MODES:
            ds = RobustDataset(root, root/'manifests/validation.csv', 'validation', size=512, stress=mode)
            ds.rows = fixed_validation_rows(ds.rows, plan['samples'], plan['seed'])
            ids = [r['id'] for r in ds.rows]
            if ids != json.loads(Path(plan['validation_ids']).read_text()):
                raise ValueError('Fixed source validation IDs changed')
            meters = {name: SegmentationMetrics() for name in result}
            for step, batch in enumerate(DataLoader(ds, batch_size=1, num_workers=4, pin_memory=True)):
                x = batch['image'].cuda()
                for name in result:
                    pred = probabilities(model, x, d4=name=='d4').argmax(1)
                    meters[name].update(pred, batch['mask'])
                if step % 64 == 0:
                    write_json(out/'status.json', dict(stage='validation', mode=mode, images=step+1))
            for name in result:
                result[name][mode] = meters[name].compute()
            print(json.dumps({'mode': mode, **{name: result[name][mode]['macro_dice'] for name in result}}), flush=True)
    scores = {name: validation_score(value) for name, value in result.items()}
    accepted = (scores['d4']['selection_score'] > scores['identity']['selection_score'] and
                scores['d4']['clean_macro_dice'] >= scores['identity']['clean_macro_dice']-plan['clean_regression_limit'])
    final = dict(validation=result, scores=scores, selected='d4' if accepted else 'identity',
                 checkpoint_sha256=file_hash(args.checkpoint), plan_sha256=file_hash(args.plan),
                 source_sha256={f:file_hash(f) for f in ['evaluate_tta.py','segmentation/tta.py']},
                 precision='FP32, TF32 disabled', samples=len(ids), seconds=time.monotonic()-start,
                 official_test_data_used=False, official_scores_used_for_selection=False)
    write_json(out/'result.json', final)
    write_json(out/'status.json', dict(stage='complete', selected=final['selected'], scores=scores))
    print(json.dumps(final['scores']), flush=True)


if __name__ == '__main__':
    main()
