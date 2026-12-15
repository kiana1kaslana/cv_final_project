"""Build v2 scientific results from completed logs and verified Kaggle receipts."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'analysis/improvement_v2'
REPORT=ROOT/'report'
MODES=['clean','grayscale','low_contrast','dark','low_resolution']
NAMES={'baseline':'Original checkpoint','robust_aug':'Appearance augmentation','robust_mixstyle':'Augmentation + MixStyle'}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def collect():
    study=ROOT/'runs/robust_study_v2'
    if read(study/'status.json')['status']!='complete':
        raise ValueError('Both training variants and full validation must finish')
    selection=read(study/'selection.json')
    baseline=read(ROOT/'runs/v2_robust_aug/baseline_validation.json')
    rows=[dict(variant='baseline',epoch=0,validation=baseline)]
    histories={}
    for candidate in selection['candidates']:
        name=candidate['variant'];run=ROOT/'runs'/('v2_'+name)
        status=read(run/'status.json')
        if status['status']!='complete' or status['completed_epochs']!=12:
            raise ValueError('Incomplete training log')
        history=[json.loads(line) for line in (run/'epochs.jsonl').read_text().splitlines()]
        if [e['epoch'] for e in history]!=list(range(1,13)):
            raise ValueError('Missing or duplicated epoch logs')
        epoch=candidate['selected_finetuning_epoch']
        val=history[epoch-1]['validation'] if epoch else baseline
        rows.append(dict(variant=name,epoch=epoch,validation=val,checkpoint_sha256=candidate['checkpoint_sha256']))
        histories[name]=history
    for row in rows:
        row['clean']=row['validation']['clean']['macro_dice']
        row['stress']=sum(row['validation'][m]['macro_dice'] for m in MODES[1:])/4
        row['selection_score']=(row['clean']+row['stress'])/2
    official=read(OUT/'official_robust_result.json')
    if official['status']!='COMPLETE' or official['checkpoint_sha256']!=selection['selected']['checkpoint_sha256']:
        raise ValueError('Official result must match the frozen source-selected checkpoint')
    full=read(study/'full_validation/metrics.json')
    if full['checkpoint_sha256']!=selection['selected']['checkpoint_sha256']:
        raise ValueError('Full evaluation uses a different checkpoint')
    result=dict(selection=selection,rows=rows,full_validation=full,official=official,
                encoding_diagnostic=read(OUT/'encoding_diagnostic_result.json'))
    tta_path=ROOT/'runs/tta_study_v2/result.json'
    if tta_path.exists():
        result['tta']=read(tta_path)
        if result['tta']['checkpoint_sha256']!=official['checkpoint_sha256']:
            raise ValueError('TTA checkpoint mismatch')
        receipt=OUT/'official_d4_result.json'
        if receipt.exists():
            result['official_d4']=read(receipt)
            if result['official_d4']['status']!='COMPLETE':
                raise ValueError('TTA official result incomplete')
    (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result,histories


def figures(result,histories):
    plt.rcParams.update({'pdf.fonttype':42,'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    colors=['#247F91','#7957A0']
    fig,axes=plt.subplots(1,3,figsize=(11,3.1),layout='constrained')
    for (name,entries),color in zip(histories.items(),colors):
        for ax,key,title in zip(axes,['clean_macro_dice','stress_macro_dice','selection_score'],
                                ['Clean source Dice','Mean stressed source Dice','Selection score']):
            baseline=result['rows'][0][{'clean_macro_dice':'clean','stress_macro_dice':'stress','selection_score':'selection_score'}[key]]
            ax.plot([0]+[e['epoch'] for e in entries],[baseline]+[e[key] for e in entries],label=NAMES[name],color=color)
            ax.set(xlabel='Additional epoch',title=title,xlim=(0,12));ax.grid(alpha=.2)
    axes[0].legend(loc='lower right',fontsize=8)
    for ext in ['png','pdf']:
        fig.savefig(OUT/f'robustness_curves.{ext}',dpi=180)
    plt.close(fig)
    # Size this figure for one CVPR column so labels remain readable in the PDF.
    plt.rcParams.update({'font.size':8})
    fig,ax=plt.subplots(figsize=(3.4,2.6),layout='constrained')
    for row,color in zip(result['rows'],['#526774']+colors):
        ax.plot(range(5),[row['validation'][m]['macro_dice'] for m in MODES],marker='o',color=color,label=NAMES[row['variant']])
    ax.set_xticks(range(5),['Clean','Gray','Low\ncontrast','Dark','Low\nresolution'])
    ax.tick_params(axis='x',labelsize=7)
    ax.set(ylabel='Macro Dice',ylim=(.6,1.0));ax.grid(axis='y',alpha=.2);ax.legend(fontsize=6.5,loc='lower right')
    for ext in ['png','pdf']:
        fig.savefig(OUT/f'robustness_comparison.{ext}',dpi=180)
    plt.close(fig)


def write_report(result):
    rows=result['rows'];selected=result['selection']['selected']
    best=next(row for row in rows if row['variant']==selected['variant'])
    official=result['official'];full=result['full_validation'];diagnostic=result['encoding_diagnostic']
    pub=float(official['public_score']);private=float(official['private_score'])
    lines=[r'\begin{table}[t]\centering\small',
           r'\begin{tabular}{lrrrr}\toprule',
           r'Method & Epoch & Clean & Stress & Score \\ \midrule']
    for row in rows:
        label={'baseline':'Original','robust_aug':'Appearance','robust_mixstyle':'Appearance + MS'}[row['variant']]
        lines.append(f"{label} & {row['epoch']} & {100*row['clean']:.2f} & {100*row['stress']:.2f} & {100*row['selection_score']:.2f}"+r' \\')
    lines += [r'\bottomrule\end{tabular}',r'\caption{Source-validation robustness, in percent, on the same 384 fixed images. Stress averages four deterministic perturbations. Epoch counts additional training after the original epoch-39 checkpoint. MS denotes MixStyle.}',r'\label{tab:robust}\end{table}',
        f"The original checkpoint has clean Dice {100*rows[0]['clean']:.2f}\\% but grayscale Dice "
        f"{100*rows[0]['validation']['grayscale']['macro_dice']:.2f}\\%. The source selection rule chooses "
        f"{NAMES[selected['variant']].lower()} at additional epoch {best['epoch']}, with clean Dice "
        f"{100*best['clean']:.2f}\\% and mean stressed Dice {100*best['stress']:.2f}\\%. "
        f"A separate evaluation on all 6,020 clean source-validation images gives Dice {100*full['macro_dice']:.2f}\\% "
        f"and mIoU {100*full['miou']:.2f}\\%. These perturbations remain synthetic-source tests and do not estimate real-image accuracy.",
        r'\begin{figure}[t]\centering',r'\includegraphics[width=\linewidth]{../analysis/improvement_v2/robustness_comparison.pdf}',
        r'\caption{A fixed source perturbation suite exposes appearance sensitivity that the clean score hides. All points use the same held-out source images; no target images supply style statistics.}',r'\end{figure}',
        r'\subsection{Official Evaluation and Encoding Diagnosis}',
        r'The official Evaluation prose~\cite{kaggle_ground_cover} specifies column-major (F-order) RLE, while the downloaded reference script uses '
        r'\texttt{mask.flatten()}, which defaults to row-major (C-order). A published second-place implementation~\cite{piyakks_reference} also uses C-order. '
        'We record this conflict and perform one controlled reserialization of all 946 frozen baseline masks, without changing '
        'class IDs, pixel labels, thresholds, or model weights. Public Dice changes from 0.24786 to 0.42751, and private Dice '
        'from 0.24979 to 0.43810. This is a serialization correction, not a learning gain. Subsequent evaluation follows the '
        'reference implementation, using C-order and a single ASCII space for an absent class. The unresolved prose conflict remains documented.',
        r'\begin{table}[t]\centering\small',r'\begin{tabular}{lrr}\toprule',
        r'Submission & Public & Private \\ \midrule',r'Original, prose F-order & 0.24786 & 0.24979 \\',
        r'Identical masks, reference C-order & 0.42751 & 0.43810 \\',
        f"Source-selected robust model, C-order & {pub:.5f} & {private:.5f}"+r' \\',
        r'\bottomrule\end{tabular}',r'\caption{Official late-submission results. The first two rows isolate encoding. Only the last two rows compare training under the same encoding and inference settings.}',r'\label{tab:official}\end{table}',
        f"With the encoding held fixed, the source-selected robust model changes public Dice by {pub-.42751:+.5f} "
        f"and private Dice by {private-.43810:+.5f}. Inference remains FP32 with 512-pixel tiles, 128-pixel overlap, "
        'probability averaging and no test-time augmentation. Input coverage, original dimensions, valid classes, and exact '
        'RLE reconstruction are audited for every image. Hidden labels and per-class official scores are unavailable.',
        'The follow-up was motivated by the initial low official result. All optimization uses only the designated training '
        'split, and all epoch/variant selection uses the fixed source-validation rule established before the new runs. '
        'We do not use target pseudo-labels, target style-statistics transfer, or leaderboard threshold search. '
        'Because this is an iterative project after an initial test result, we do not present the follow-up as an untouched, '
        'single-shot benchmark or a controlled comparison against published pretrained solutions.']
    if 'tta' in result:
        tta=result['tta'];scores=tta['scores']
        if 'official_d4' in result:
            d4=result['official_d4']
            idx=next(i for i,line in enumerate(lines) if line.startswith('Source-selected robust model, C-order'))
            lines.insert(idx+1,f"Same robust model + D4, C-order & {float(d4['public_score']):.5f} & {float(d4['private_score']):.5f}"+r' \\')
            lines=[line.replace('Only the last two rows compare training under the same encoding and inference settings.',
                'Rows two and three compare training at fixed inference settings. Row four changes only the inference rule.') for line in lines]
        lines += [r'\subsection{Fixed Rotation--Reflection Inference}',
            'After the robustness-model score was observed, we preregistered one fixed inference candidate: '
            'the eight rotations and reflections of the square (D4). We invert each spatial transform and average '
            'class probabilities before argmax. No scales, thresholds, or additional weights are searched. '
            'The same 384 source-validation images and five views compare identity and D4 in FP32 with TF32 disabled. '
            'The paired source selection score increases from '
            f"{scores['identity']['selection_score']:.5f} to {scores['d4']['selection_score']:.5f}; clean Dice changes from "
            f"{scores['identity']['clean_macro_dice']:.5f} to {scores['d4']['clean_macro_dice']:.5f}. "
            f"The fixed source rule selects {tta['selected']}. This is an inference change, not further training."]
        if 'official_d4' in result:
            d4=result['official_d4']
            lines += [f"The frozen D4 candidate scores public Dice {float(d4['public_score']):.5f} and private Dice "
                f"{float(d4['private_score']):.5f}, compared with {pub:.5f}/{private:.5f} for identity inference on "
                'the same checkpoint. Both use C-order RLE and identical original-resolution tiling. '
                'D4 requires eight model evaluations per tile. The official input list, source hashes, masks and CSV '
                'are audited and supplied. This comparison was also conducted after earlier official feedback; '
                'source selection prevents direct leaderboard ranking of the candidate but does not erase that chronology.']
    (REPORT/'v2_results.tex').write_text('\n\n'.join(lines),encoding='utf-8')
    abstract=("We study four-class aerial ground-cover segmentation without external pretrained weights. Four randomly initialized "
        "U-Net variants test context aggregation and boundary supervision on 24,080 training images and 6,020 source-validation images. "
        "The highest initial validation macro Dice is 97.15\\%, but official cross-source performance is substantially lower. "
        "A controlled serialization diagnostic separates a format error from model quality: identical masks score 0.42751 public "
        "Dice using the reference encoder instead of 0.24786 using the order stated in the prose. We then compare source-only appearance "
        "augmentation with an additional MixStyle variant, continuing our own scratch-trained checkpoint. "
        f"Source validation selects a model with official public Dice {pub:.5f} and private Dice {private:.5f}. "
        "The work includes factorial ablations, robustness measurements, complete logs and checkpoint provenance. "
        "We distinguish validation gains, encoding corrections and actual cross-source learning gains, and disclose the iterative evaluation protocol.")
    if 'official_d4' in result:
        d4=result['official_d4']
        abstract += f" A fixed D4 inference rule selected on source validation obtains public/private Dice {float(d4['public_score']):.5f}/{float(d4['private_score']):.5f}."
    (REPORT/'v2_abstract.tex').write_text(abstract,encoding='utf-8')
    conclusion=("This project produces a reproducible four-class segmentation pipeline trained without external weights. "
        "The initial architecture ablation yields small synthetic-validation differences, whereas official evaluation exposes both "
        "a submission-encoding discrepancy and substantial cross-source error. Source-only robustness training provides a separate "
        f"experiment, with official public/private Dice {pub:.5f}/{private:.5f} for the source-selected model. "
        "The results support checking the full evaluation path and appearance robustness alongside architecture. "
        "Further work should replicate training seeds and establish independent scene-level validation where provenance permits. "
        "Code, checkpoints, all epoch logs, encoding audits and official receipts are supplied for inspection.")
    if 'official_d4' in result:
        d4=result['official_d4']
        conclusion += f" Fixed D4 inference separately yields official public/private Dice {float(d4['public_score']):.5f}/{float(d4['private_score']):.5f}."
    (REPORT/'v2_conclusion.tex').write_text(conclusion,encoding='utf-8')


if __name__=='__main__':
    result,histories=collect()
    figures(result,histories)
    write_report(result)
    print(json.dumps({'selected':result['selection']['selected'],'official':result['official']}))
