"""Stress tests on source-validation backgrounds with synthetic lakes. No model fitting."""
from pathlib import Path
from PIL import Image,ImageEnhance
import csv,json
import torch
import numpy as np
from scipy.ndimage import gaussian_filter
from v3_views import view,model_for
from segmentation.utils import write_json
B=Path('analysis/improvement_v5')
TEMP=Path('.v3/lakes')
SOURCE=Path('data/syntheworld')
def run():
    # Independent, deterministic stress suite. Avoid overlap with the source training split.
    rows=list(csv.DictReader((SOURCE/'manifests/validation.csv').open()))
    rng=np.random.default_rng(36287)
    ids=rng.choice(len(rows),64,replace=False)
    TEMP.mkdir(exist_ok=True)
    model=model_for('aug','cuda')
    torch.set_num_threads(2)
    records=[]
    for i,idx in enumerate(ids):
        row=rows[idx]
        rgb=Image.open(SOURCE/row['image']).convert('RGB').resize((512,512))
        rgb=np.float32(ImageEnhance.Color(rgb).enhance(.38))
        rgb=rgb*np.float32([.82,.9,1.03])+5
        gt=np.asarray(Image.open(SOURCE/row['mask']).resize((512,512),0))
        # Low-frequency random edges, varying area, cast shade, diffuse specular variation.
        def noise(n):
            return np.array(Image.fromarray(rng.standard_normal((n,n)).astype('f')).resize((512,512),3))
        y,x=np.mgrid[-1.:1.:512j,-1.:1.:512j]
        rad=[.12,.24,.55,.95][(i//2)%4]
        d=((x-rng.uniform(-.65,.65))**2+(y-rng.uniform(-.65,.65))**2)**.5
        lake=d+noise(6)*.07+noise(30)*.012+noise(110)*.003<rad
        # Dark, green, blue and brown water, equal representation over radii and split.
        col=[[18,34,46],[51,75,56],[46,79,102],[102,95,71]][i//8%4]
        surf=noise(4)*5+noise(50)*1.2+noise(512)*rng.uniform(1,5)
        rgb[lake]=(np.float32(col)+surf[:,:,None])[lake]
        rgb=gaussian_filter(rgb,(.65,.65,0)).clip(0,255).astype('uint8')
        truth=(gt==2)|lake
        records.append(dict(index=i,source=row['id'],colour=col,radius=rad,water_pixels=int(truth.sum())))
        dest=TEMP/f'{i}.npz'
        if not dest.exists():
            im=Image.fromarray(rgb)
            a,b=[view(model,im,torch.device('cuda'),sz,2).cpu().numpy() for sz in [512,320]]
            np.savez(dest,rgb=rgb,truth=truth,p=a[2].astype('f2'),q=b[2].astype('f2'),original=a.argmax(0)==2)
    write_json(B/'water_stress_manifest.json',records)
if __name__=='__main__':run()
