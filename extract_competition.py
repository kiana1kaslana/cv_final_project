"""Unpack only hash-pinned competition inputs. VAL remains separate from test and training."""
from pathlib import Path, PurePosixPath
import argparse, hashlib, json, zipfile

def extract(archive, split):
    val=split=='val'
    path='runs/v3_val_only/manifest.json' if val else 'official_runs/robust_d4_v2/frozen_plan.json'
    expected=json.loads(Path(path).read_text())['images' if val else 'inputs']
    output=Path('.v3/val_only' if val else 'official_evaluation/inputs')
    output.mkdir(exist_ok=True,parents=True)
    with zipfile.ZipFile(archive) as z:
        available={}
        for entry in z.infolist():
            f=PurePosixPath(entry.filename)
            if f.suffix!='.png' or ('Allowed_in_the_VAL_folder_ONLY' in f.parts)!=val:continue
            if f.name in available:raise ValueError('Duplicate file name')
            available[f.name]=entry
        for row in expected:
            f=row['file']
            if Path(f).name!=f or f not in available:raise ValueError('Unknown image '+f)
            content=z.read(available[f])
            if hashlib.sha256(content).hexdigest()!=row['sha256']:raise ValueError('Hash mismatch '+f)
            dest=output/f
            if dest.exists() and dest.read_bytes()!=content:raise ValueError('Existing input differs '+f)
            if not dest.exists():dest.write_bytes(content)
    if len(list(output.glob('*.png')))!=len(expected):raise ValueError('Unexpected image count')
    print('Verified',len(expected),split,'images')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('archive',type=Path)
    p.add_argument('--split',required=True,choices=['val','test'])
    a=p.parse_args()
    extract(a.archive,a.split)
