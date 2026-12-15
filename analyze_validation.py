"""Record per-image errors and reproducible diagnostic panels on validation only."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader
from segmentation.data import SegmentationDataset
from segmentation.metrics import SegmentationMetrics
from segmentation.model import build_model
from segmentation.utils import load_checkpoint, file_hash, write_json, colorize, seed_all


def diagnose(checkpoint, root, output, device='cuda', workers=4):
    state=load_checkpoint(checkpoint)
    config=state['config']
    seed_all(config.get('seed',42))
    if file_hash(root/'manifests/validation.csv')!=state['manifest_hashes']['validation']:
        raise ValueError('Validation manifest mismatch')
    dataset=SegmentationDataset(root,root/'manifests/validation.csv','validation',config['size'])
    loader=DataLoader(dataset,batch_size=config['batch_size'],num_workers=workers,shuffle=False)
    model=build_model(config['model']).to(device)
    model.load_state_dict(state['model']);model.eval()
    output.mkdir(parents=True,exist_ok=True)
    rows=[];matrices=[]
    with torch.inference_mode():
        for batch in loader:
            with torch.autocast(device_type=torch.device(device).type,enabled=str(device).startswith('cuda')):
                pred=model(batch['image'].to(device))['logits'].argmax(1).cpu()
            for identifier,prediction,target in zip(batch['id'],pred,batch['mask']):
                metric=SegmentationMetrics();metric.update(prediction,target)
                result=metric.compute();matrices.append(metric.matrix)
                row={'id':identifier,'macro_dice':result['macro_dice'],'miou':result['miou'],
                     'pixel_accuracy':result['pixel_accuracy']}
                for category,stats in result['per_class'].items():
                    row[category+'_dice']=stats['dice'];row[category+'_pixels']=stats['support_pixels']
                rows.append(row)
    with (output/'per_image.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    np.savez_compressed(output/'confusions.npz',matrices=np.stack(matrices),ids=np.asarray([r['id'] for r in rows]))
    global_metric=SegmentationMetrics();global_metric.matrix=np.stack(matrices).sum(0)
    # Selection is explicitly diagnostic, never an unbiased visual sample.
    candidates=[i for i,r in enumerate(rows) if r['macro_dice'] is not None]
    worst=min(candidates,key=lambda i:rows[i]['macro_dice'])
    water=[i for i,r in enumerate(rows) if r['water_pixels']>=.01*config['size']**2]
    selected=[('fixed_first',0),('worst_macro_dice',worst),
              ('worst_pixel_accuracy',min(candidates,key=lambda i:rows[i]['pixel_accuracy']))]
    if water: selected.append(('worst_water_with_1pct_support',min(water,key=lambda i:rows[i]['water_dice'])))
    records=[]
    import matplotlib
    font=ImageFont.truetype(str(Path(matplotlib.get_data_path())/'fonts/ttf/DejaVuSans.ttf'),24)
    with torch.inference_mode():
        for label,index in selected:
            item=dataset[index]
            # Preserve the evaluation batch shape: AMP kernels can differ slightly
            # between a batch of four and a single-image rerun.
            start=index//config['batch_size']*config['batch_size']
            batch_images=torch.stack([dataset[i]['image'] for i in
                                      range(start,min(start+config['batch_size'],len(dataset)))])
            with torch.autocast(device_type=torch.device(device).type,enabled=str(device).startswith('cuda')):
                prediction=model(batch_images.to(device))['logits'].argmax(1)[index-start].cpu().numpy()
            panel_metric=SegmentationMetrics();panel_metric.update(prediction,item['mask'])
            if not np.array_equal(panel_metric.matrix,matrices[index]):
                raise RuntimeError('Diagnostic panel differs from the recorded per-image evaluation')
            rgb=Image.fromarray(np.uint8(np.clip((item['image'].permute(1,2,0).numpy()*.5+.5)*255,0,255)))
            target=item['mask'].numpy();error=np.zeros((*target.shape,3),dtype=np.uint8)
            error[(prediction!=target)&(target!=255)]=(218,71,51)
            error[target==255]=(160,160,160)
            size=config['size'];canvas=Image.new('RGB',(4*size,size+38),'white');draw=ImageDraw.Draw(canvas)
            for j,(heading,picture) in enumerate(zip(('Input','Ground truth','Prediction','Error: red / ignore: gray'),
                                                      (rgb,colorize(target),colorize(prediction),Image.fromarray(error)))):
                draw.text((j*size+10,6),heading,fill='black',font=font);canvas.paste(picture,(j*size,38))
            canvas.save(output/(label+'.png'))
            records.append({'selection':label,'index':index,**rows[index]})
    write_json(output/'diagnostics.json',{'checkpoint_sha256':file_hash(checkpoint),'samples':len(dataset),
               'split':'synthetic_validation','official_kaggle_score':False,
               'global_metrics':global_metric.compute(),'selected_panels':records,
               'selection_note':'One fixed first sample and explicitly worst-scoring diagnostic cases; no test images used.'})
    return global_metric.compute()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--data-root',type=Path,default=Path('data/syntheworld'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    args=parser.parse_args()
    print(json.dumps(diagnose(args.checkpoint,args.data_root,args.output,args.device,args.workers),indent=2))
