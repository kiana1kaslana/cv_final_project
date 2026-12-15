"""Create quantitative report content only from completed, authenticated records."""
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from summarize_experiments import collect
from segmentation.utils import write_json


def generate():
    rows=collect(ROOT/'runs','full')
    by_name={r['variant']:r for r in rows}
    baseline=by_name['baseline'];best=max(rows,key=lambda r:r['macro_dice'])
    evaluations={name:json.loads((ROOT/'runs'/f'full_{name}'/'evaluation/metrics.json').read_text())
                 for name in by_name}
    bootstrap=json.loads((ROOT/'analysis/paired_bootstrap.json').read_text())
    for name in by_name:
        if bootstrap['checkpoint_sha256'][name]!=evaluations[name]['checkpoint_sha256']:
            raise ValueError('Bootstrap and reported checkpoint identities differ')
    point=lambda value:f'{100*value:.2f}'
    lines=[r'\input{../analysis/full_table}',
           r'\paragraph{Overall comparison.} '+f"The {best['variant']} variant obtains the highest measured validation macro Dice, "
           f"{point(best['macro_dice'])}\\%, with mIoU {point(best['miou'])}\\%. "
           f"Its difference from the baseline is {100*(best['macro_dice']-baseline['macro_dice']):+.2f} percentage points. "
           'Every result uses the complete 6,020-image synthetic validation set. '
           'Selection uses unrounded Dice values; displayed values can tie after rounding. '
           'These values do not measure performance on the official competition test set. '
           'The comparison uses one training seed and therefore does not establish a statistically stable ranking.']
    changes={name:100*(r['macro_dice']-baseline['macro_dice']) for name,r in by_name.items()}
    interaction=100*(by_name['combined']['macro_dice']-by_name['context']['macro_dice']-
                    by_name['boundary']['macro_dice']+baseline['macro_dice'])
    lines.append(r'\paragraph{Factorial effects.} '+
                 f"Relative to the baseline, context, boundary supervision, and their combination change macro Dice by "
                 f"{changes['context']:+.2f}, {changes['boundary']:+.2f}, and {changes['combined']:+.2f} percentage points, respectively. "
                 f"The difference-of-differences interaction is {interaction:+.2f} points. "
                 'This descriptive interaction is specific to this architecture, optimization recipe, and seed; '
                 'it is not evidence that the modules interact the same way on unseen domains.')
    combined = by_name['combined']; boundary_row = by_name['boundary']
    lines.append(
        f"Compared with boundary-only supervision, the combined variant changes macro Dice by "
        f"{100*(combined['macro_dice']-boundary_row['macro_dice']):+.3f} points and boundary F1 by "
        f"{100*(combined['boundary_f1']-boundary_row['boundary_f1']):+.3f} points, while adding "
        f"{(combined['parameters']-boundary_row['parameters'])/1e6:.2f} million parameters. "
        'Final model selection follows the predefined validation-Dice rule; '
        'the other checkpoints are retained to make this accuracy--cost trade-off inspectable.'
    )
    intervals=[]
    for name in ('context','boundary','combined'):
        result=bootstrap['comparisons'][name]
        low,high=result['percentile_95_interval_pp']
        intervals.append(f"{name}: {result['difference_from_baseline_pp']:+.3f} [{low:+.3f}, {high:+.3f}]")
    lines.append(r'\paragraph{Validation resampling.} '+
                 f"We use {bootstrap['draws']:,} paired bootstrap resamples of validation images "
                 r'with replacement~\cite{efron1979bootstrap}. '+
                 'The same image multiplicities are applied to all variants, and global confusion matrices are re-aggregated before computing Dice. '
                 r'Differences from the baseline and 95\% percentile intervals (percentage points) are '+
                 '; '.join(intervals)+'. '
                 'These are conditional, descriptive intervals for fixed checkpoints. They exclude training-seed and checkpoint-selection uncertainty, '
                 'do not correct for related-scene correlations, and do not measure cross-domain performance.')
    lines.extend([r'\begin{table}[t]',r'\centering\small',r'\begin{tabular}{lrrrr}',r'\toprule',
                  r'Variant & Other & Buildings & Water & Trees \\',r'\midrule'])
    for row in rows:
        lines.append(row['variant'].capitalize()+' & '+' & '.join(point(row[c+'_dice']) for c in ('other','buildings','water','trees'))+r' \\')
    lines.extend([r'\bottomrule\end{tabular}',r'\caption{Classwise Dice (\%) on the full synthetic validation set.}',
                  r'\label{tab:classes}\end{table}'])
    worst=min(('other','buildings','water','trees'),key=lambda c:best[c+'_dice'])
    lines.append(r'\paragraph{Classwise behaviour.} '+
                 f"For the selected variant, {worst} has the lowest Dice ({point(best[worst+'_dice'])}\\%), "
                 f"while water reaches {point(best['water_dice'])}\\%. "
                 'Water accounts for only about 1.51\\% of training pixels and 1.56\\% of validation pixels. '
                 'Its score is reported explicitly because pixel accuracy alone can hide minority-class errors. '
                 'Boundary F1 measures class-agnostic transitions and should be read alongside semantic class scores.')
    classes=('other','buildings','water','trees')
    matrix=evaluations[best['variant']]['confusion_matrix']
    error_pixels=sum(matrix[i][j] for i in range(4) for j in range(4) if i!=j)
    pair=max(((i,j) for i in range(4) for j in range(i+1,4)),
             key=lambda pair:matrix[pair[0]][pair[1]]+matrix[pair[1]][pair[0]])
    pair_pixels=matrix[pair[0]][pair[1]]+matrix[pair[1]][pair[0]]
    if error_pixels:
        lines.append(f"In the selected model, confusion between {classes[pair[0]]} and {classes[pair[1]]} "
                     f"accounts for {100*pair_pixels/error_pixels:.2f}\\% of all misclassified valid pixels "
                     '(counting both directions). This identifies an aggregate error concentration; '
                     'visual examples are used to inspect its appearance rather than establish causality.')
    boundary=evaluations['boundary'];base=evaluations['baseline']
    lines.append(r'\paragraph{Boundary behaviour.} '+
                 f"The boundary-only variant changes transition precision by "
                 f"{100*(boundary['boundary_precision']-base['boundary_precision']):+.2f} points "
                 f"and transition recall by {100*(boundary['boundary_recall']-base['boundary_recall']):+.2f} points "
                 f"relative to the baseline. Its boundary F1 change is "
                 f"{100*(boundary['boundary_f1']-base['boundary_f1']):+.2f} points. "
                 'These measurements use boundaries extracted from semantic predictions, not the auxiliary head output.')
    lines.extend([r'\begin{figure*}[t]',r'\centering',
                  r'\includegraphics[width=0.96\textwidth]{../docs/figures/full_learning.pdf}',
                  r'\caption{Full-validation learning curves. Each model has the same epoch budget; checkpoint selection uses macro Dice.}',
                  r'\label{fig:learning}\end{figure*}',
                  r'\begin{table}[t]',r'\centering\small',r'\begin{tabular}{lrrr}',r'\toprule',
                  r'Variant & Params (M) & Time (h) & Best epoch \\',r'\midrule'])
    for row in rows:
        lines.append(f"{row['variant'].capitalize()} & {row['parameters']/1e6:.2f} & "
                     f"{row['training_validation_seconds']/3600:.2f} & {row['best_epoch']}"+r' \\')
    lines.extend([r'\bottomrule\end{tabular}',r'\caption{Model size and measured training plus epoch-validation time on one RTX 4090. Download, checkpoint serialization, and final analysis are excluded.}',
                  r'\label{tab:cost}\end{table}'])
    selected_logs=[json.loads(line) for line in (ROOT/'runs'/f"full_{best['variant']}"/'epochs.jsonl').read_text().splitlines()]
    final=selected_logs[-1]['validation']['macro_dice']
    lines.append(r'\paragraph{Optimization and cost.} '+
                 f"The selected model's best checkpoint is at epoch {best['best_epoch']} of {best['epochs']}; "
                 f"its final-epoch validation Dice is {point(final)}\\%. "
                 f"Context aggregation adds {(by_name['context']['parameters']-baseline['parameters'])/1e6:.2f} million parameters "
                 f"({100*(by_name['context']['parameters']/baseline['parameters']-1):.2f}\\%), "
                 f"whereas the boundary head adds only {by_name['boundary']['parameters']-baseline['parameters']} parameters. "
                 'Thus a context gain cannot be attributed to receptive field independently of model capacity. '
                 'Loss magnitudes across boundary and non-boundary variants are not directly comparable because the objectives contain different terms.')
    (ROOT/'report/full_results.tex').write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
    abstract = (
        'We study four-class aerial ground-cover segmentation under a strict prohibition on pretrained weights. '
        'A randomly initialized U-Net is evaluated with independently enabled multi-scale context aggregation '
        'and auxiliary boundary supervision. Four variants are each trained for 40 epochs on 24,080 designated '
        'synthetic images and evaluated on the same 6,020-image validation split. '
        f"The highest measured macro Dice is {point(best['macro_dice'])}\\% ({best['variant']}), "
        f"compared with {point(baseline['macro_dice'])}\\% for the baseline. "
        f"Boundary-only supervision changes semantic-transition boundary F1 by "
        f"{100*(boundary['boundary_f1']-base['boundary_f1']):+.2f} percentage points. "
        'The study includes a factorial ablation, classwise measurements, paired image-bootstrap comparisons, '
        'failure inspection, and auditable checkpoints and logs. Results are conditional on one training seed '
        'and the supplied split; no official test score or claim of real-image generalization is made.'
    )
    (ROOT/'report/full_abstract.tex').write_text(abstract+'\n',encoding='utf-8')
    combined_exceeds = by_name['combined']['macro_dice'] > max(by_name[n]['macro_dice'] for n in ('context','boundary'))
    combination_sentence = (
        'The combination exceeds both individual modifications on this validation run, but its ranking requires independent replication. '
        if combined_exceeds else
        'Combining the two modifications does not exceed the better individual modification on this validation run. '
    )
    conclusion = (
        'We implement and evaluate a complete segmentation pipeline using random initialization and the designated data split. '
        f"Across four equal-budget runs, validation selects {best['variant']} with macro Dice "
        f"{point(best['macro_dice'])}\\%, a {100*(best['macro_dice']-baseline['macro_dice']):+.2f}-point difference from the baseline. "
        + combination_sentence +
        'The measured boundary and semantic scores support separate evaluation of geometric detail and class assignment. '
        'Further work should repeat the ablation across training seeds, establish scene-independent validation where provenance permits, '
        'and evaluate the frozen model on independently sourced test data. '
        'The delivered code, checkpoints, training records, and inference checks make the reported experiment reproducible.'
    )
    (ROOT/'report/full_conclusion.tex').write_text(conclusion+'\n',encoding='utf-8')
    write_json(ROOT/'analysis/factorial_effects.json',{'unit':'percentage_points','metric':'validation_macro_dice',
               'difference_from_baseline':changes,'interaction':interaction,'single_seed':True,'official_kaggle_score':False})
    write_json(ROOT/'analysis/error_summary.json',{'variant':best['variant'],
               'largest_confusion_pair':[classes[i] for i in pair],
               'pair_error_pixels':pair_pixels,'all_error_pixels':error_pixels,
               'fraction_of_errors':pair_pixels/error_pixels if error_pixels else None})
    print('Wrote full_results.tex from completed real experiments.')


if __name__=='__main__':generate()
