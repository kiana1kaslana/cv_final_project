"""Package the completed project, retaining initial and follow-up evidence."""
import argparse
import json
import shutil
import zipfile
from pathlib import Path
from segmentation.utils import load_checkpoint, file_hash, write_json
from package_submission import archive
from export_checkpoint import export


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    root=Path(__file__).resolve().parent
    destination=a.output.resolve()
    if destination.exists() and any(destination.iterdir()):
        raise ValueError('Choose an empty output directory; retain the old release')
    study=root/'runs/robust_study_v2'
    if read(study/'status.json')['status']!='complete':
        raise ValueError('Robustness study is not complete')
    result=read(root/'analysis/improvement_v2/results.json')
    selected=result['selection']['selected']
    if file_hash(root/selected['checkpoint'])!=selected['checkpoint_sha256']:
        raise ValueError('Selected checkpoint hash mismatch')
    if result['official']['status']!='COMPLETE':
        raise ValueError('Official evaluation is not complete')
    official=root/'official_runs/robust_selected_v2'
    audit=read(official/'audit.json')
    if not audit['passed'] or audit['images']!=946 or audit['rows']!=3784 or audit['rle_order']!='C':
        raise ValueError('Official prediction audit incomplete')
    if audit['csv_sha256']!=file_hash(official/'robust_selected_v2.csv'):
        raise ValueError('Official CSV changed')
    if result['official']['csv_sha256']!=audit['csv_sha256']:
        raise ValueError('Official receipt uses a different CSV')
    backup=read(root/'analysis/improvement_v2/local_backup_verification.json')
    if not backup['passed']:
        raise ValueError('Required server backups not verified')
    tta_study=root/'runs/tta_study_v2'
    tta_official=root/'official_runs/robust_d4_v2'
    if result.get('tta',{}).get('selected')=='d4':
        d4_audit=read(tta_official/'audit.json')
        d4_receipt=result['official_d4']
        if not d4_audit['passed'] or d4_receipt['status']!='COMPLETE':
            raise ValueError('D4 evaluation incomplete')
        if file_hash(tta_official/'robust_d4_v2.csv')!=d4_receipt['csv_sha256'] or d4_audit['csv_sha256']!=d4_receipt['csv_sha256']:
            raise ValueError('D4 CSV differs from audited submission')
        if not read(root/'analysis/improvement_v2/d4_backup_verification.json')['passed']:
            raise ValueError('D4 backup unverified')
    runs=[root/'runs'/f'full_{v}' for v in ['baseline','context','boundary','combined']]
    runs += [root/'runs'/f'v2_{v}' for v in ['robust_aug','robust_mixstyle']]
    checkpoints=[]
    for run in runs:
        config=read(run/'config.json')
        for name in ['best.pt','last.pt']:
            path=run/name;state=load_checkpoint(path)
            if state['config']!=config:
                raise ValueError('Checkpoint config mismatch: '+str(path))
            if name=='last.pt' and state['epoch']!=config['epochs']:
                raise ValueError('Incomplete checkpoint: '+str(path))
            checkpoints.append(path)
    deliver={
        '04_experiment_report.pdf':root/'report/main_v2.pdf',
        '05_presentation.pptx':root/'deliverables/presentation_v2.pptx',
        '展示提词与时间安排.txt':root/'deliverables/展示提词与时间安排.txt',
        '项目说明与复现指南.pdf':root/'deliverables/项目说明与复现指南_v2.pdf',
        **{f'项目流程图.{ext}':root/f'docs/figures/项目流程图_v2.{ext}' for ext in ['pdf','png','svg']}}
    for path in deliver.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    destination.mkdir(parents=True,exist_ok=True)
    sources=list(root.glob('*.py'))+[root/'README.md',root/'requirements.txt',root/'requirements-reproduce.txt',root/'run_pilot.sh',root/'official_test_status.json']
    for folder,extensions in {'segmentation':{'.py'},'tests':{'.py'},'configs':{'.yaml'},
        'docs':{'.py','.mjs','.md','.mmd','.svg','.png','.pdf'},
        'report':{'.py','.tex','.bib','.sty','.bst'},'analysis':{'.json','.csv','.tex','.png','.pdf'}}.items():
        sources += [f for f in (root/folder).rglob('*') if f.is_file() and f.suffix.lower() in extensions
                    and f.name!='baseline_reference_order_C.csv']
    archive(destination/'01_code_and_reproduction.zip',root,sources)
    archive(destination/'02_checkpoints.zip',root,checkpoints)
    logs=[]
    for run in runs+[study,tta_study]:
        logs += [f for f in run.rglob('*') if f.is_file() and f.suffix.lower() in {'.json','.jsonl','.csv','.txt','.log','.png','.pdf','.npz'}]
    logs += [root/'data/syntheworld'/f for f in ['audit.json','download_manifest.json','class_map.json','SHA256SUMS','manifests/train.csv','manifests/validation.csv']]
    archive(destination/'03_training_logs.zip',root,logs)
    evidence=[f for f in official.rglob('*') if f.is_file() and not f.suffix.lower()=='.pt']
    evidence += [f for f in tta_official.rglob('*') if f.is_file()]
    evidence += [f for f in (root/'analysis/improvement_v2').glob('*') if f.is_file() and f.suffix in ['.json','.txt','.csv']]
    archive(destination/'06_official_evaluation.zip',root,evidence)
    for name,path in deliver.items():
        shutil.copy2(path,destination/name)
    export(root/selected['checkpoint'],destination/'selected_model.pt')
    write_json(destination/'selected_model.json',dict(**selected,inference=result.get('tta',{}).get('selected','identity'),tile=512,overlap=128,rle_order='C'))
    write_json(destination/'official_results.json',dict(encoding_diagnostic=result['encoding_diagnostic'],robust_model=result['official'],d4=result.get('official_d4')))
    (destination/'提交前阅读.txt').write_text(
        '这是更新版提交材料，保留原版压缩包供追溯。\n'
        '将01代码、02检查点和03日志解压到同一父目录，合并 ground_cover_project。\n'
        '课程提交核心为代码、checkpoint、训练日志和04论文。05为10分钟展示，06为官方评测证据与预测。\n'
        '最新论文源文件：report/main_v2.tex；姓名、学号和实际分工待填写。\n'
        'selected_model.pt为精简推理权重；继续训练使用02中的完整检查点。\n'
        '不使用外部预训练权重。后续训练只使用指定训练集，epoch和变体由源验证规则选择。\n'
        '初始F编码成绩为0.24786/0.24979，同一预测C编码为0.42751/0.43810。编码修正不是训练提升。\n'
        '增强模型Public/Private为0.46405/0.49317；同一权重加固定D4推理后为0.51390/0.53034，两项均超过0.5。\n'
        '若selected_model.json中inference为d4，用predict_d4.py生成最终预测；这是固定8视角概率平均，不需要额外权重。\n'
        'Kaggle提交已执行，eLearning未自动上传。请组员审阅材料、填写署名后提交。\n'
        '数据全集及API凭证均不随包分发，下载来源和校验记录在代码与日志中。\n',encoding='utf-8')
    manifest={f.name:{'bytes':f.stat().st_size,'sha256':file_hash(f)} for f in sorted(destination.iterdir()) if f.is_file()}
    write_json(destination/'FILE_MANIFEST.json',manifest)
    print(json.dumps({'output':str(destination),'files':len(manifest),'selected':selected},ensure_ascii=False))


if __name__=='__main__':
    main()
