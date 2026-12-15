"""Compare baseline and strongest modified variant on declared validation cases."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from segmentation.data import SegmentationDataset
from segmentation.model import build_model
from segmentation.utils import load_checkpoint, colorize, write_json, file_hash, seed_all
from summarize_experiments import collect


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,default=Path('data/syntheworld'))
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    args=p.parse_args()
    results=collect(Path('runs'),'full')
    best=max(results,key=lambda r:r['macro_dice'])
    modified=max((r for r in results if r['variant']!='baseline'),key=lambda r:r['macro_dice'])
    variants=['baseline',modified['variant']]
    diagnostic=json.loads((Path('runs')/f"full_{best['variant']}"/'diagnostics/diagnostics.json').read_text())
    cases=[next(r for r in diagnostic['selected_panels'] if r['selection']==name)
           for name in ('fixed_first','worst_pixel_accuracy')]
    models=[];hashes={}
    for variant in variants:
        path=Path('runs')/f'full_{variant}'/'best.pt';state=load_checkpoint(path)
        seed_all(state['config'].get('seed',42))
        if file_hash(args.data_root/'manifests/validation.csv')!=state['manifest_hashes']['validation']:
            raise ValueError('Validation manifest mismatch')
        model=build_model(state['config']['model']).to(args.device);model.load_state_dict(state['model']);model.eval()
        models.append(model);hashes[variant]=file_hash(path)
    dataset=SegmentationDataset(args.data_root,args.data_root/'manifests/validation.csv','validation',512)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'pdf.fonttype':42})
    fig,axes=plt.subplots(2,4,figsize=(10,5.7),layout='constrained')
    with torch.inference_mode():
        for row,case in enumerate(cases):
            item=dataset[case['index']]
            if item['id']!=case['id']:raise ValueError('Diagnostic ID no longer matches the manifest')
            rgb=dataset.store.image(dataset.rows[case['index']]['image']).convert('RGB')
            predictions=[m(item['image'][None].to(args.device))['logits'].argmax(1)[0].cpu().numpy() for m in models]
            panels=[rgb,colorize(item['mask']),*[colorize(prediction) for prediction in predictions]]
            for col,panel in enumerate(panels):
                axes[row,col].imshow(panel);axes[row,col].set_xticks([]);axes[row,col].set_yticks([])
                for spine in axes[row,col].spines.values():spine.set_visible(False)
            axes[row,0].set_ylabel('Fixed first' if row==0 else 'Lowest accuracy',fontsize=12)
            axes[row,0].set_xlabel(case['id'],fontsize=12)
    for ax,title in zip(axes[0],['Input','Ground truth','Baseline',modified['variant'].capitalize()]):ax.set_title(title)
    out=Path('docs/figures');out.mkdir(parents=True,exist_ok=True)
    fig.savefig(out/'full_qualitative.pdf',bbox_inches='tight')
    fig.savefig(out/'full_qualitative.png',dpi=180,bbox_inches='tight');plt.close(fig)
    write_json('analysis/qualitative_provenance.json',{'precision':'FP32','device':args.device,
               'variants':variants,'checkpoint_sha256':hashes,'cases':cases,
               'case_selection_model':best['variant'],'selection_note':
               'Fixed first validation sample and minimum pixel-accuracy sample for the globally selected model. '
               'Modified comparator is selected by highest validation Dice among the three modified variants. '
               'The deliberately difficult second row is diagnostic and not representative.'})


if __name__=='__main__':main()
