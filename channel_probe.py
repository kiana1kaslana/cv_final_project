"""A second stress suite covering thinner streams, ripples and smaller ponds."""
from v5_water_probe import *
import argparse
from segmentation.hydro import water_parts,expand_water
from segmentation.channels import narrow_water
from segmentation.utils import file_hash
from score_val_roofs import get,FILENAMES
OUT=Path('analysis/improvement_v6')
def generate():
    rng=np.random.default_rng(47712)
    rows=list(csv.DictReader((SOURCE/'manifests/validation.csv').open()))
    skip={x['source'] for x in json.loads((B/'water_stress_manifest.json').read_text())}
    ids=rng.choice([i for i,row in enumerate(rows) if row['id'] not in skip],48,replace=False)
    model=model_for('aug','cuda')
    torch.set_num_threads(2)
    y,x=np.mgrid[:512,:512]
    for i,idx in enumerate(ids):
        r=rows[idx]
        im=Image.open(SOURCE/r['image']).convert('RGB').resize((512,512))
        rgb=np.float32(ImageEnhance.Color(im).enhance(.4))*np.float32([.83,.94,1.05])
        mask=np.asarray(Image.open(SOURCE/r['mask']).resize((512,512),0))
        phase=rng.uniform(0,6)
        mid=rng.uniform(100,390)
        dx=x-mid-70*np.sin(phase+y/96)
        if i%4<2:shape=np.abs(dx)<rng.uniform(11,45)+np.sin(y/42)*5
        else:shape=(x-mid)**2+(y-240)**2<rng.uniform(24,85)**2
        col=[[30,45,46],[40,72,98],[47,65,53],[72,74,60],[19,29,38],[37,48,38]][i//8]
        rough=rng.normal(0,rng.uniform(3,10),size=(512,512))+2*np.sin(y*.9)+2*np.cos(y/34)
        rgb[shape]=(np.float32(col)+rough[:,:,None])[shape]
        rgb=gaussian_filter(rgb,(.62,.62,0)).clip(0,255).astype('uint8')
        dest=TEMP/f'channel_{i}.npz'
        if not dest.exists():
            p,q=[view(model,Image.fromarray(rgb),torch.device('cuda'),s,2).cpu().numpy()[2] for s in [512,320]]
            np.savez(dest,p=p,q=q,rgb=rgb,truth=shape|(mask==2))
def evaluate(check):
    file=OUT/'channel_selection.json'
    grid=[(s,m) for s in [4,4.5,5] for m in [1500,3000]]
    if check:grid=[tuple(json.loads(file.read_text())['selected']['options'])]
    counts={k:np.zeros(7,'int64') for k in ['baseline']+grid}
    for kind in ['channel','lake','val']:
        for i in range(int(check),{'channel':48,'lake':64,'val':100}[kind],2):
            if kind=='val':
                rgb=np.asarray(Image.open('.v3/val_only/'+FILENAMES[i]).convert('RGB'))
                p,q=get(i,0)[2],get(i,1)[2]
            else:
                with np.load(TEMP/(('channel_' if kind=='channel' else '')+f'{i}.npz')) as a:
                    rgb,p,q,t=[a[k] for k in ['rgb','p','q','truth']]
            parts=water_parts(rgb,np.float32(p),np.float32(q))
            ori=expand_water(parts,3,4000,True)
            for k in counts:
                m=ori if k=='baseline' else narrow_water(rgb,parts,ori,*k)
                if kind=='val':counts[k][6]+=int(m.sum())
                else:counts[k][(slice(0,3) if kind=='channel' else slice(3,6))]+=[int((m&t).sum()),int(m.sum()),int(t.sum())]
    def metric(k):
        a,b,c,d,e,f,g=counts[k].tolist()
        return dict(options=k,channels=round(2*a/(b+c),5),lakes=round(2*d/(e+f),5),val_pixels=g)
    baseline=metric('baseline')
    candidates=[metric(k) for k in grid]
    selected=candidates[0] if check else max((m for m in candidates if m['val_pixels']<18000 and m['lakes']>baseline['lakes']-.03),key=lambda m:m['channels']+m['lakes']-m['val_pixels']/300000)
    write_json(OUT/('channel_check.json' if check else 'channel_selection.json'),dict(baseline=baseline,candidates=candidates,selected=selected,
        hashes={f:file_hash(f) for f in ['channel_probe.py','segmentation/channels.py']}))
    print(baseline,selected,flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    if not args.check:generate()
    evaluate(args.check)
