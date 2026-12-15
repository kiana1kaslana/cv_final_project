"""Verify the exact server TTA archive before extraction or shutdown."""
import json
from pathlib import Path
from zipfile import ZipFile
from segmentation.utils import file_hash, write_json

root=Path(__file__).resolve().parent
out=root/'analysis/improvement_v2'
status=json.loads((out/'tta_server_status.json').read_text())
if status['stage']!='ready_for_local_backup':
    raise ValueError('Server computation incomplete')
expected=status['archive']
archive=root/'progress_backups/robust_v2/robust_d4_v2.zip'
if archive.stat().st_size!=expected['bytes'] or file_hash(archive)!=expected['sha256']:
    raise ValueError('Archive size/hash mismatch')
with ZipFile(archive) as z:
    if z.testzip():
        raise ValueError('ZIP CRC mismatch')
    for name in z.namelist():
        path=(root/name).resolve()
        if not path.is_relative_to(root) or not name.startswith(('runs/tta_study_v2/','official_runs/robust_d4_v2/')):
            raise ValueError('Unexpected archive path')
    z.extractall(root)
result=json.loads((root/'runs/tta_study_v2/result.json').read_text())
if result['checkpoint_sha256']!=file_hash(root/'runs/v2_robust_aug/best.pt'):
    raise ValueError('TTA checkpoint differs from local backup')
if result['selected']=='d4':
    run=root/'official_runs/robust_d4_v2'
    audit=json.loads((run/'audit.json').read_text())
    if not audit['passed'] or file_hash(run/'robust_d4_v2.csv')!=audit['csv_sha256']:
        raise ValueError('D4 submission integrity check failed')
write_json(out/'d4_backup_verification.json',dict(passed=True,archive=expected,
    checkpoint_sha256=result['checkpoint_sha256'],selected=result['selected']))
print(json.dumps(dict(passed=True,selected=result['selected'])))
