"""Fixed, label-free prediction views. No model updates, test-set statistics or pseudo-labels."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from predict import starts
from segmentation.model import build_model
from segmentation.tta import probabilities
from segmentation.utils import load_checkpoint, file_hash, write_json

MODELS = {
    'aug': ('runs/v2_robust_aug/best.pt','5dbd8f13bc46114f9450603fb17a856625b7413cd33b31b88c4c0d0a9a004c17'),
    'mix': ('runs/v2_robust_mixstyle/best.pt','45229135861784b6c5eed9cd2866e1a3db7e75d5113876d2ac922694db82ba36'),
}
def model_for(name, device):
    path,sha=MODELS[name]
    if file_hash(path)!=sha:
        raise ValueError('Wrong checkpoint')
    state=load_checkpoint(path)
    model=build_model(state['config']['model'])
    model.load_state_dict(state['model'])
    return model.eval().to(device, memory_format=torch.channels_last)

@torch.inference_mode()
def view(model, image, device, size=512, chunk=4, mode='rgb'):
    x=torch.from_numpy(np.array(image.convert('RGB'))).to(device).permute(2,0,1)[None].float()/127.5-1
    h,w=x.shape[-2:]
    if mode=='gray':
        x=(x*x.new_tensor([.299,.587,.114])[None,:,None,None]).sum(1,keepdim=True).expand(-1,3,-1,-1)
    elif mode=='smooth':
        x=F.avg_pool2d(F.pad(x,(1,1,1,1),mode='reflect'),3,stride=1)
    elif mode!='rgb':
        raise ValueError(mode)
    x=F.pad(x,(0,max(512-w,0),0,max(512-h,0)),mode='replicate')
    ph,pw=x.shape[-2:]
    total=x.new_zeros(4,ph,pw)
    count=x.new_zeros(ph,pw)
    for y in starts(ph,512,384):
        for left in starts(pw,512,384):
            tile=x[:,:,y:y+512,left:left+512]
            if size!=512:
                tile=F.interpolate(tile,(size,size),mode='bilinear',align_corners=False,antialias=True)
            with torch.autocast('cuda',enabled=device.type=='cuda',dtype=torch.float16):
                p=probabilities(model,tile,chunk_size=chunk)
            if size!=512:
                p=F.interpolate(p,(512,512),mode='bilinear',align_corners=False)
            total[:,y:y+512,left:left+512]+=p[0]
            count[y:y+512,left:left+512]+=1
    p=(total/count)[...,:h,:w]
    if not torch.isfinite(p).all():
        raise ValueError('Invalid probabilities')
    return p

def val_files():
    root=Path('.v3/val_only')
    files=sorted(root.glob('*.png'))
    if len(files)!=100:
        raise ValueError('Expected only the competition VAL directory with 100 images')
    known=json.loads(Path('official_runs/robust_d4_v2/frozen_plan.json').read_text())['inputs']
    if {f.name for f in files}&{f['file'] for f in known} or {file_hash(f) for f in files}&{f['sha256'] for f in known}:
        raise ValueError('Official test overlap')
    return files

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--views',nargs='+',default=['aug_512_rgb'])
    a.add_argument('--chunk',type=int,default=2)
    args=a.parse_args()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(2)
    files=val_files()
    output=Path('runs/v3_val_only')
    write_json(output/'manifest.json',{'source':'Allowed_in_the_VAL_folder_ONLY','validation_only':True,
        'overlap_with_test_ids_or_sha256':0,'images':[{'file':f.name,'sha256':file_hash(f)} for f in files]})
    for key in args.views:
        name,size,mode=key.split('_')
        model=model_for(name,device)
        out=Path('.v3/cache')/key
        out.mkdir(parents=True,exist_ok=True)
        begin=time.monotonic()
        for i,f in enumerate(files):
            dest=out/(f.stem+'.npy')
            if not dest.exists():
                with Image.open(f) as im:
                    p=view(model,im,device,int(size),args.chunk,mode)
                with dest.with_suffix('.tmp').open('wb') as fp:
                    np.save(fp,p.half().cpu().numpy(),allow_pickle=False)
                dest.with_suffix('.tmp').replace(dest)
            if (i+1)%20==0:
                print(key,i+1,round(time.monotonic()-begin,1),flush=True)
        del model
if __name__=='__main__':
    main()
