"""Small read-only progress snapshot for the source study and frozen inference."""
import json
from pathlib import Path

root=Path(__file__).resolve().parent


def read(relative):
    path=root/relative
    return json.loads(path.read_text()) if path.exists() else {}


study=read('runs/robust_study_v2/status.json')
result={'study':study.get('status'),'active':study.get('variant')}
for variant in ['robust_aug','robust_mixstyle']:
    state=read('runs/v2_'+variant+'/status.json')
    result[variant]={k:state[k] for k in ['status','completed_epochs','best_score',
                                        'clean_macro_dice','stress_macro_dice'] if k in state}
finish=read('official_runs/robust_selected_v2/status.json')
result['finish_stage']=finish.get('stage')
result['predictions']=len(list((root/'official_runs/robust_selected_v2/predictions/masks').glob('*.png')))
if study.get('status')=='failed' or finish.get('stage')=='failed':
    result['error']=study.get('error') or finish.get('error')
print('WATCH_BEGIN')
print(json.dumps(result,indent=2))
print('WATCH_END')
