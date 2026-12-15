"""Generate a fixed coordinate sample exclusively from VAL, without displaying predictions."""
from pathlib import Path
import json
import random
from PIL import Image, ImageDraw
import numpy as np
from segmentation.utils import write_json

base=Path('analysis/improvement_v4')
out=Path('.v3/sheets')
files=sorted(Path('.v3/val_only').glob('*.png'))
assert len(files)==100
rng=random.Random(240614)
records=[]
for block in range(4):
    sheet=Image.new('RGB',(1100,1060),'white')
    dr=ImageDraw.Draw(sheet)
    for idx in range(100):
        f=files[idx]
        im=Image.open(f).convert('RGB')
        x,y=[rng.randint(30,z-31) for z in im.size]
        records.append(dict(file=f.name,x=x,y=y,block=block))
        a,b=26+(idx%10)*107,18+(idx//10)*104
        thumb=im.crop((x-34,y-34,x+35,y+35)).resize((103,103))
        sheet.paste(thumb,(a,b))
        if idx%10==0:dr.text((1,b+42),str(idx//10),fill='black')
        if idx//10==0:dr.text((a+48,1),str(idx%10),fill='black')
        for dx,dy in [(1,0),(-1,0),(0,-1),(0,1)]:
            dr.line((a+51+dx*4,b+51+dy*4,a+51+dx*9,b+51+dy*9),fill=(255,65,90),width=1)
    sheet.save(out/f'points-{block}.png')
write_json(base/'points.json',records)
