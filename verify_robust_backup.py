"""Verify remote archive hashes and safely restore their project-relative files."""
import json
import zipfile
from pathlib import Path
from segmentation.utils import file_hash, write_json

root=Path(__file__).resolve().parent
analysis=root/'analysis/improvement_v2'
manifest=json.loads((analysis/'server_backup_manifest.json').read_text())
records=[]
for item in manifest['archives']:
    path=root/'progress_backups/robust_v2'/Path(item['path']).name
    if not path.exists() or path.stat().st_size!=item['bytes']:
        continue
    if file_hash(path)!=item['sha256']:
        raise ValueError('Downloaded archive hash mismatch')
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError('Archive CRC failed')
        for member in archive.infolist():
            destination=(root/member.filename).resolve()
            allowed=('official_runs/robust_selected_v2/','runs/robust_study_v2/',
                     'runs/v2_robust_aug/','runs/v2_robust_mixstyle/')
            if not member.filename.startswith(allowed) or not destination.is_relative_to(root):
                raise ValueError('Unexpected archive destination')
        archive.extractall(root)
    records.append({**item,'local_path':str(path),'sha256_verified':True,'zip_crc_verified':True})
passed=len(records)==len(manifest['archives'])
if passed and file_hash(root/manifest['selected']['checkpoint'])!=manifest['selected']['checkpoint_sha256']:
    raise ValueError('Restored selected checkpoint hash mismatch')
write_json(analysis/'local_backup_verification.json',dict(passed=passed,archives=records,selected=manifest['selected']))
print(json.dumps({'passed':passed,'verified_archives':len(records),'expected_archives':len(manifest['archives'])}))
