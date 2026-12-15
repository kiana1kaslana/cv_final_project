"""Package completed full experiments; refuse incomplete or mismatched records."""
import argparse
import json
import shutil
import zipfile
from pathlib import Path
from segmentation.utils import file_hash, load_checkpoint, write_json
from summarize_experiments import collect, VARIANTS
from export_checkpoint import export


def archive(destination, root, files):
    unique = sorted(set(Path(f).resolve() for f in files))
    with zipfile.ZipFile(destination, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for file in unique:
            if not file.is_relative_to(root) or not file.is_file() or file.is_symlink():
                raise ValueError(f'Unexpected package input: {file.name}')
            z.write(file, str(Path('ground_cover_project') / file.relative_to(root)))
    with zipfile.ZipFile(destination) as z:
        if z.testzip() is not None:
            raise RuntimeError(f'ZIP verification failed: {destination.name}')


def package(root, destination, report, slides):
    root = root.resolve()
    if destination.exists() and any(destination.iterdir()):
        raise ValueError('Use an empty delivery directory to avoid overwriting earlier releases')
    rows = collect(root / 'runs', 'full')
    if not json.loads((root/'analysis/postprocess_status.json').read_text()).get('complete'):
        raise ValueError('Full postprocessing must complete before final packaging')
    bootstrap=json.loads((root/'analysis/paired_bootstrap.json').read_text())
    if any((r['training_samples'], r['validation_samples']) != (24080, 6020) for r in rows):
        raise ValueError('Final package requires complete official course splits')
    best = max(rows, key=lambda r: r['macro_dice'])
    for name in VARIANTS:
        run = root / 'runs' / f'full_{name}'
        environment = json.loads((run / 'environment.json').read_text())
        # Check the code that produced the trained model, not optional packaging/rendering helpers.
        for path, digest in environment['source_sha256'].items():
            normalized = path.replace('\\', '/')
            if normalized == 'train.py' or normalized.startswith('segmentation/'):
                if file_hash(root / normalized) != digest:
                    raise ValueError(f'Training source changed since the run: {normalized}')
        for checkpoint in ('best.pt', 'last.pt'):
            state = load_checkpoint(run / checkpoint)
            if state['config'] != json.loads((run / 'config.json').read_text()):
                raise ValueError(f'Checkpoint configuration mismatch: {name}/{checkpoint}')
            if checkpoint == 'last.pt' and state['epoch'] != state['config']['epochs']:
                raise ValueError(f'Incomplete last checkpoint: {name}')
            if checkpoint == 'best.pt':
                evaluation = json.loads((run / 'evaluation/metrics.json').read_text())
                if evaluation['checkpoint_epoch'] != state['epoch']:
                    raise ValueError(f'Best checkpoint/evaluation mismatch: {name}')
                if evaluation.get('checkpoint_sha256') != file_hash(run / checkpoint):
                    raise ValueError(f'Evaluation does not authenticate this checkpoint: {name}')
                if bootstrap['checkpoint_sha256'][name] != evaluation['checkpoint_sha256']:
                    raise ValueError(f'Bootstrap does not authenticate this checkpoint: {name}')
    for file in (report, slides, root/'deliverables/项目说明与复现指南.pdf', root/'docs/figures/项目流程图.pdf'):
        if not file.is_file():
            raise FileNotFoundError(file)
    destination.mkdir(parents=True, exist_ok=True)
    selection = {'variant': best['variant'], 'selection_rule': 'highest full-validation macro Dice',
                 'checkpoint': f"runs/full_{best['variant']}/best.pt", 'metrics': best,
                 'checkpoint_sha256': file_hash(root/f"runs/full_{best['variant']}/best.pt"),
                 'test_data_used_for_selection': False}
    write_json(root/'analysis/selected_model.json', selection)

    source = list(root.glob('*.py')) + [root/'README.md',root/'requirements.txt',root/'requirements-reproduce.txt',root/'run_pilot.sh',root/'official_test_status.json']
    for folder, extensions in {
        'segmentation': {'.py'}, 'tests': {'.py'}, 'configs': {'.yaml'},
        'docs': {'.py','.mjs','.md','.mmd','.svg','.png','.pdf'},
        'report': {'.py','.tex','.bib','.sty','.bst'}, 'analysis': {'.json','.csv','.tex','.png','.pdf'}
    }.items():
        source.extend(p for p in (root/folder).rglob('*') if p.is_file() and p.suffix.lower() in extensions)
    archive(destination/'01_code_and_reproduction.zip',root,source)
    checkpoints = [root/'runs'/f'full_{name}'/file for name in VARIANTS for file in ('best.pt','last.pt')]
    archive(destination/'02_checkpoints.zip',root,checkpoints)
    logs=[]
    for prefix in ('pilot','full'):
        for name in VARIANTS:
            run=root/'runs'/f'{prefix}_{name}'
            logs.extend(p for p in run.rglob('*') if p.is_file() and p.suffix.lower() in {'.json','.jsonl','.csv','.txt','.png','.pdf','.npz'})
    logs.extend(root/'data/syntheworld'/p for p in ('audit.json','download_manifest.json','class_map.json','SHA256SUMS','manifests/train.csv','manifests/validation.csv'))
    archive(destination/'03_training_logs.zip',root,logs)
    shutil.copy2(report,destination/'04_experiment_report.pdf')
    shutil.copy2(slides,destination/'05_presentation.pptx')
    shutil.copy2(root/'deliverables/项目说明与复现指南.pdf',destination/'项目说明与复现指南.pdf')
    for extension in ('pdf','png','svg'):
        shutil.copy2(root/f'docs/figures/项目流程图.{extension}',destination/f'项目流程图.{extension}')
    write_json(destination/'selected_model.json',selection)
    export(root/selection['checkpoint'],destination/'selected_model.pt')
    shutil.copy2(root/'official_test_status.json',destination/'official_test_status.json')
    (destination/'提交前阅读.txt').write_text(
        '01 代码包、02 检查点包、03 训练日志包、04 课程论文是课程提交材料。\n'
        '复现时将01、02、03解压到同一父目录，合并其中的ground_cover_project目录，再进入该目录按README运行。\n'
        '05 是10分钟展示。姓名、学号与分工留空，提交前自行填写。\n'
        '论文可编辑源文件在代码包的report/main.tex；展示PPTX可以直接编辑。\n'
        '四组正式实验以 full_ 开头；pilot_ 是管线试跑，不作为全量结论。\n'
        '按验证 Dice 选择的模型见 selected_model.json。未使用预训练权重。\n'
        'selected_model.pt 是体积较小的推理权重，直接供 predict.py 使用；恢复训练用02包中的完整检查点。\n'
        '官方数据和成绩状态见 official_test_status.json；本地验证成绩不等于官方成绩。\n'
        '数据全集未打包，下载版本、脚本与校验值均随代码提供。\n'
        '没有自动上传到 eLearning 或 Kaggle，提交前请审阅论文和材料。\n',encoding='utf-8')
    files=[p for p in destination.iterdir() if p.is_file()]
    manifest={p.name:{'bytes':p.stat().st_size,'sha256':file_hash(p)} for p in sorted(files)}
    write_json(destination/'FILE_MANIFEST.json',manifest)
    return manifest


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('.'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--slides',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(package(args.root,args.output,args.report,args.slides),indent=2))
