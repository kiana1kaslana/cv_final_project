"""Join local audits to official API scores by submission ID, file name, byte size and hash."""
import json,hashlib
from pathlib import Path
import sys
def read(f):return json.loads(Path(f).read_text(encoding='utf-8'))
def file_hash(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def assemble(n):
    assert Path('report').exists()
    entries=read(f'analysis/improvement_v{n}/api_latest.json')['submissions']
    out=[]
    for i in range(3,n+1):
        dir=Path(f'analysis/improvement_v{i}')
        receipt=read(next(dir.glob('*_receipt.json')))
        record=next(e for e in entries if str(e['ref'])==str(receipt['ref']))
        file=receipt['file']
        path=Path('official_runs')/file[:-4]
        audit=read(path/'audit.json')
        assert audit['passed'] and audit['images']==946 and audit['rows']==3784
        assert record['status']=='COMPLETE' and record['file_name']==file and record['bytes']==receipt['bytes']==(path/file).stat().st_size
        assert receipt['sha256']==audit['csv_sha256']==file_hash(path/file)
        plan=read(path/'frozen_plan.json')
        for f,h in plan['source_sha256'].items(): assert file_hash(Path(f))==h,f
        out.append(dict(version=i,ref=record['ref'],file=file,public_score=record['public_score'],private_score=record['private_score'],sha256=receipt['sha256'],status=record['status']))
    (Path('analysis')/'final_verified.json').write_text(json.dumps(out,indent=2))
    print([(r['version'],r['public_score'],r['private_score']) for r in out])
    return out
if __name__=='__main__':assemble(int(sys.argv[1]))
