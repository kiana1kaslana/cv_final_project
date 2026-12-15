"""Visual inspection sheets for the separate VAL-only directory. Coordinates in [0,100]."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np
import sys
files=sorted(Path('.v3/val_only').glob('*.png'))
assert len(files)==100
font=ImageFont.truetype('arial.ttf',13)
dest=Path('.v3/sheets')
dest.mkdir(exist_ok=True,parents=True)
for page in range(5):
    sheet=Image.new('RGB',(5*260,4*280),'#edefef')
    for j,f in enumerate(files[page*20:(page+1)*20]):
        x,y=j%5*260,j//5*280
        img=Image.open(f).convert('RGB').resize((250,250))
        sheet.paste(img,(x+5,y+24))
        draw=ImageDraw.Draw(sheet,'RGBA')
        draw.text((x+5,y+4),f'{j+page*20:02d}    {f.stem}',fill='black',font=font)
        for k in range(1,10):
            u,v=x+5+k*25,y+24+k*25
            for t in range(1,10):
                draw.point((u,y+24+25*t),fill=(255,255,200,175))
            draw.line((u,y+24,u,y+28),fill='yellow')
            draw.line((x+5,v,x+9,v),fill='yellow')
            if k%2==0:
                draw.text((u-5,y+9),str(k*10),fill='#345',font=font)
    sheet.save(dest/f'val-{page}.png')
