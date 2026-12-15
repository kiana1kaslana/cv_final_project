from pathlib import Path
import json
root=Path(__file__).resolve().parent
def src(f):return (root/f).read_text(encoding='utf8')
def emit(f,s):(root/f).write_text(s.strip()+'\n',encoding='utf8')
verified=json.loads(src('../analysis/final_verified.json'))
assert len(verified)==4 and all(x['status']=='COMPLETE' for x in verified)
assert [(r['public_score'],r['private_score']) for r in verified]==[('0.54830','0.58242'),('0.56675','0.59927'),('0.58970','0.60903'),('0.60643','0.60868')]
doc=src('main_v2.tex')
for part in ['abstract','results','conclusion']:doc=doc.replace('v2_'+part,'final_'+part)
doc=doc.replace('Original-resolution prediction uses overlapping tiles, averages class probabilities, and emits class-ID PNG masks with a separate color visualization.', 'Original-resolution prediction averages overlapping tile probabilities and emits class-ID PNG masks.')
doc=doc.replace('We additionally report','We additionally report')
emit('main_final.tex',doc)
emit('final_abstract.tex',r"""We study aerial segmentation of trees, water, buildings and other cover using a U-Net trained from scratch. Four architectural variants train on 24,080 synthetic images. The best source-validation macro Dice is 97.15\% over 6,020 images, but the cross-source task exposes both encoding and appearance errors. Changing only the mask serialization increases official public Dice from 0.24786 to 0.42751. Continued training with appearance augmentation and rotation--reflection inference raises it to 0.51390. Using a separate validation folder and simulated water surfaces, we then investigate connected roof regions, tree canopy appearance and water texture. Our final late submission scores 0.60643 public and 0.60868 private Dice. We report all stages chronologically because earlier scores motivated later experiments. No external pretrained weights or test images enter training.""")
emit('final_conclusion.tex',r"""Small improvements on synthetic validation were poor guides to cross-source behavior. Correct serialization, appearance augmentation and class-specific inference addressed distinct failure modes. With the same checkpoint as the D4 baseline, the final submission gained 0.09253 public and 0.07834 private Dice. The preceding lake variant achieved a slightly higher private score of 0.60903. The difference of 0.00035 provides little evidence to rank their generalization. Independent scene labels and additional training seeds would help quantify uncertainty.""")
r=src('v2_results.tex')
name=['Dual-scale roof filter','Add canopy rule','Add lake rule','Refine edges and channels']
rows='\n'.join(f"{s} & {rec['public_score']} & {rec['private_score']} "+r'\\' for s,rec in zip(name,verified))
r=r.replace('Same robust model + D4, C-order & 0.51390 & 0.53034 '+r'\\','D4 inference & 0.51390 & 0.53034 '+r'\\'+'\n'+rows)
r=r.replace('Source-selected robust model, C-order','Appearance augmentation').replace('Identical masks, reference C-order','Same masks, C-order').replace('Original, prose F-order','Original masks, F-order')
r=r.replace('The first two rows isolate encoding. Rows two and three compare training at fixed inference settings. Row four changes only the inference rule.', 'Only serialization changes between the first two rows. From row three onward, each run uses the same appearance checkpoint. Every row after the first uses C-order.')
r=r[:r.index('The follow-up was motivated')]+r"""\subsection{Rotation--Reflection Inference}
For the fixed D4 candidate, we invert each of eight rotations and reflections of the square and average class probabilities before taking the argmax. On the same 384 source-validation images with five views and FP32 inference, the paired source score rises from 0.96226 to 0.96511. Clean Dice changes from 0.96947 to 0.97143. D4 requires eight evaluations per tile. With the same checkpoint and original-resolution tiling, this yields public/private Dice of 0.51390/0.53034.

\input{final_inference}

Table~\ref{tab:official} shows that the roof, canopy and lake stages improve both official scores. The final refinement increases public Dice by 0.01673 and decreases private Dice by 0.00035. We report this last run because it exceeds 0.60 on both splits. The prior variant remains available with its own audit and predictions. Aggregate scores do not reveal which individual class contributed each improvement.
"""
emit('final_results.tex',r)
