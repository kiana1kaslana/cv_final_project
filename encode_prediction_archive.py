"""Re-encode frozen masks with an explicit RLE order; no inference or training."""
import argparse
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path
import numpy as np
from PIL import Image


def encode(binary, order):
    if order not in ('C','F'):
        raise ValueError('Specify C or F')
    flat = np.asarray(binary,dtype=np.uint8).reshape(-1,order=order)
    if not np.isin(flat,[0,1]).all():
        raise ValueError('Expected binary mask')
    changes = np.flatnonzero(np.diff(np.r_[np.uint8(0),flat,np.uint8(0)])) + 1
    changes[1::2] -= changes[::2]
    return ' '.join(map(str,changes)) if len(changes) else ' '


def decode(text, shape, order):
    tokens = np.fromstring(text,sep=' ',dtype=np.int64) if text.strip() else np.array([],dtype=np.int64)
    if len(tokens)%2:
        raise ValueError('Odd RLE token count')
    pairs=tokens.reshape(-1,2)
    size=int(np.prod(shape))
    if len(pairs):
        starts=pairs[:,0]-1; ends=starts+pairs[:,1]
        if np.any(starts<0) or np.any(pairs[:,1]<=0) or np.any(ends>size) or np.any(starts[1:]<ends[:-1]):
            raise ValueError('Invalid RLE ranges')
    result=np.zeros(size,dtype=np.uint8)
    for start,length in pairs:
        result[start-1:start-1+length]=1
    return result.reshape(shape,order=order)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-archive',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--order',choices=['C','F'],required=True)
    args=p.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    csv.field_size_limit(32*1024*1024)
    manifest=[]
    with zipfile.ZipFile(args.input_archive) as z, args.output.open('w',newline='',encoding='utf-8') as f:
        info=json.loads(z.read('predictions/prediction_manifest.json'))
        writer=csv.DictWriter(f,fieldnames=['id','class','predicted']);writer.writeheader()
        seen=set()
        for entry in info['files']:
            stem=Path(entry['input']).stem
            if stem in seen:
                raise ValueError('Duplicate image ID')
            seen.add(stem)
            payload=z.read('predictions/'+entry['mask'].replace('\\','/'))
            mask=np.array(Image.open(io.BytesIO(payload)))
            if list(mask.shape)!=entry['shape'] or not np.isin(mask,range(4)).all():
                raise ValueError('Mask shape/classes differ from manifest')
            for cls in range(4):
                text=encode(mask==cls,args.order)
                if not np.array_equal(decode(text,mask.shape,args.order),mask==cls):
                    raise ValueError('RLE round-trip failed')
                writer.writerow({'id':f'{stem}_{cls}','class':cls,'predicted':text})
            manifest.append({'image':entry['input'],'mask_sha256':hashlib.sha256(payload).hexdigest(),'shape':list(mask.shape)})
    with args.output.open('rb') as f:
        digest=hashlib.file_digest(f,'sha256').hexdigest()
    report={'passed':True,'order':args.order,'images':len(manifest),'rows':len(manifest)*4,
        'mask_pixels_changed':False,'rle_round_trip_verified':True,'csv_sha256':digest,'masks':manifest}
    args.output.with_suffix('.validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='masks'}))


if __name__=='__main__':
    main()
