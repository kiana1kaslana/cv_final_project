"""Retain the original report and create the extended v2 manuscript source."""
from pathlib import Path

root=Path(__file__).resolve().parent
text=(root/'main.tex').read_text(encoding='utf-8')
replacements={
    r'Ground-Cover Segmentation from Scratch:\\Multi-Scale Context and Boundary Supervision':
    r'Ground-Cover Segmentation from Scratch:\\Architecture, Appearance Robustness, and Evaluation',
    r'\input{full_abstract}':r'\input{v2_abstract}',
    r'\input{full_conclusion}':r'\input{v2_conclusion}',
    'Test images are never used for gradients, pseudo-label generation, augmentation design, or parameter selection.':
    'Test images never enter gradient updates or pseudo-label training. The initial architecture study precedes test access. A later robustness study follows the first official evaluation; its fixed source-only selection protocol and this chronology are reported separately.',
    r'\section{Experiments}':r'\input{v2_method}'+'\n\n'+r'\section{Experiments}',
    r'\subsection{Qualitative Analysis}':r'\input{v2_results}'+'\n\n'+r'\subsection{Qualitative Analysis}'+'\nThe following panels diagnose the initial four-way architecture experiment. They use the original checkpoints, not the later robustness checkpoints.\n',
    'Input, ground truth, baseline, and the best modified variant by validation Dice.':
    'Input, ground truth, baseline, and the combined model from the initial architecture study.',
    'The second is the lowest-pixel-accuracy sample of the selected overall model, chosen explicitly for failure diagnosis.':
    'The second is the lowest-pixel-accuracy sample of the original combined model, chosen explicitly for failure diagnosis.',
    'No official competition test files or hidden-label scores were available; real-image and cross-source generalization remain unmeasured.':
    'Official results measure cross-source performance separately from source validation. The follow-up was motivated by an already observed official score, so it is an iterative study rather than an untouched single-shot evaluation. No test labels, target pseudo-labels or target statistics are used in training.',
    'Each mask is encoded in column-major, one-indexed run-length encoding. We verify encoding by decoding it and reconstructing the original class mask exactly. Actual submission still requires the official test files and platform access.':
    'The final encoder uses explicit row-major, one-indexed run-length encoding to match the downloaded reference code, after the isolated diagnostic described above. Empty masks use one ASCII space. We verify exact reconstruction and original dimensions for every image. Official API receipts identify each submitted file and score.'
}
for old,new in replacements.items():
    if text.count(old)!=1:
        raise ValueError(f'Expected one source passage: {old[:100]}')
    text=text.replace(old,new)
(root/'main_v2.tex').write_text(text,encoding='utf-8')
print('Prepared main_v2.tex. Build quantitative inputs only after completed experiments.')
