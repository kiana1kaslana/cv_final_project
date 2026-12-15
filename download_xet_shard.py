"""Bounded, checksummed alternative for one official public archive."""
import argparse
import os
import shutil
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True)
    p.add_argument('--filename',default='data/train-00002-of-00024.zip')
    a=p.parse_args()
    root=Path(a.root).resolve()
    if shutil.disk_usage(root).free < 3*1024**3:
        raise RuntimeError('Need 3 GiB free before starting a single archive')
    os.environ['HF_ENDPOINT']='https://hf-mirror.com'
    os.environ['HF_HOME']=str(root/'.hf_runtime')
    os.environ['HF_XET_SHARD_CACHE_SIZE_LIMIT']='67108864'
    os.environ['HF_XET_HIGH_PERFORMANCE']='1'
    os.environ['HF_HUB_DOWNLOAD_TIMEOUT']='60'
    os.environ['HF_HUB_ETAG_TIMEOUT']='20'
    os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
    os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN']='1'
    from huggingface_hub import hf_hub_download
    from segmentation.utils import file_hash
    from stage_server_data import TRUSTED_SUMS,REVISION
    if file_hash(root/'SHA256SUMS') != TRUSTED_SUMS:
        raise ValueError('Wrong official manifest')
    sums={line.split(maxsplit=1)[1].lstrip('*').removeprefix('./'):line.split()[0]
          for line in (root/'SHA256SUMS').read_text().splitlines()}
    if a.filename not in sums or not a.filename.startswith('data/') or not a.filename.endswith('.zip'):
        raise ValueError('Unknown official archive')
    print('Starting',a.filename,flush=True)
    result=hf_hub_download('emiliiia/SyntheWorld-Ground-Cover-4Class',repo_type='dataset',
                           revision=REVISION,filename=a.filename,local_dir=root,token=False)
    if file_hash(result)!=sums[a.filename]:
        raise ValueError('Downloaded archive checksum mismatch')
    print('VERIFIED',a.filename,Path(result).stat().st_size,flush=True)

if __name__=='__main__':
    main()
