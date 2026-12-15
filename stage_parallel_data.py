"""Four bounded resumable downloads of the pinned official data; no extraction."""
import argparse
import concurrent.futures
import json
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
import requests
from segmentation.utils import file_hash,write_json
from segmentation.data import safe_path
from stage_server_data import TRUSTED_SUMS,REVISION
from prepare_server_metadata import metadata

MAX_ARCHIVE=550_000_000
RESERVE=2*1024**3

def download(root,name,digest):
    target=root/name; target.parent.mkdir(exist_ok=True)
    marker=root/'extracted'/(target.name+'.json')
    if target.is_file() and file_hash(target)==digest:
        pass
    else:
        partial=target.with_suffix('.partial')
        url=f'https://hf-mirror.com/datasets/emiliiia/SyntheWorld-Ground-Cover-4Class/resolve/{REVISION}/{name}'
        progress=root/'progress';progress.mkdir(exist_ok=True)
        for attempt in range(6):
            try:
                size=partial.stat().st_size if partial.exists() else 0
                with requests.get(url,headers={'Range':f'bytes={size}-'} if size else {},
                                  stream=True,timeout=(20,60)) as response:
                    response.raise_for_status()
                    append=size>0 and response.status_code==206
                    if append and not response.headers.get('Content-Range','').startswith(f'bytes {size}-'):
                        raise ValueError('Unexpected Content-Range')
                    size=size if append else 0
                    began=time.monotonic();last=0;initial=size
                    with partial.open('ab' if append else 'wb') as f:
                        for chunk in response.iter_content(256*1024):
                            if shutil.disk_usage(root).free < RESERVE:
                                raise RuntimeError('Stopping to preserve 2 GiB free space')
                            if size+len(chunk)>MAX_ARCHIVE:
                                raise ValueError('Unexpected archive size above 550 MB bound')
                            f.write(chunk);size+=len(chunk)
                            now=time.monotonic()
                            if now-last>15:
                                write_json(progress/(target.name+'.json'),{'shard':name,'bytes':size,
                                           'bytes_per_second':(size-initial)/max(1,now-began),'verified':False})
                                last=now
                if file_hash(partial)!=digest:
                    raise ValueError('SHA256 mismatch: '+name)
                partial.replace(target)
                break
            except requests.RequestException as e:
                print(json.dumps({'retry':attempt+1,'shard':name,'error_type':type(e).__name__}),flush=True)
                if attempt==5: raise
                delay=min(60,10*(attempt+1))
                if isinstance(e,requests.HTTPError) and e.response is not None and e.response.status_code==429:
                    delay=max(delay,min(300,int(e.response.headers.get('Retry-After','60'))))
                time.sleep(delay)
    with zipfile.ZipFile(target) as z:
        for entry in z.infolist(): safe_path(root,entry.filename)
        uncompressed=sum(e.file_size for e in z.infolist())
    marker.parent.mkdir(exist_ok=True)
    write_json(marker,{'sha256':digest,'uncompressed_bytes':uncompressed,'storage':'zip'})
    write_json(root/'progress'/(target.name+'.json'),{'shard':name,'bytes':target.stat().st_size,'verified':True})
    print('VERIFIED '+name,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True)
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();root=Path(a.root)
    if not 1<=a.workers<=4: p.error('Use 1 to 4 download workers')
    metadata(root)
    if file_hash(root/'SHA256SUMS')!=TRUSTED_SUMS: raise ValueError('Wrong official checksum manifest')
    sums={line.split(maxsplit=1)[1].lstrip('*').removeprefix('./'):line.split()[0]
          for line in (root/'SHA256SUMS').read_text().splitlines()}
    names=[f'data/train-{i:05d}-of-00024.zip' for i in range(24)]+[f'data/validation-{i:05d}-of-00006.zip' for i in range(6)]
    # Check final compressed footprint before launching concurrent writes.
    existing=sum((root/n).stat().st_size for n in names if (root/n).is_file())
    remaining=sum(MAX_ARCHIVE for n in names if not (root/n).is_file())
    free=shutil.disk_usage(root).free
    if remaining+RESERVE>free: raise RuntimeError(f'Capacity guard: remaining_bound={remaining}, free={free}')
    (root/'progress').mkdir(exist_ok=True)
    print(json.dumps({'existing_bytes':existing,'remaining_upper_bound':remaining,'free_bytes':free,'reserve':RESERVE}),flush=True)
    # Alternate training and validation archives so each source becomes available incrementally.
    names=sorted(names,key=lambda n:(int(Path(n).name.split('-')[1])//4,0 if 'validation' in n else 1,n))
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        jobs=[pool.submit(download,root,n,sums[n]) for n in names]
        for job in concurrent.futures.as_completed(jobs):job.result()
    subprocess.run([sys.executable,'stage_server_data.py','--root',str(root),'--archive-only','--train-shards','24','--val-shards','6'],check=True)

if __name__=='__main__':
    main()
