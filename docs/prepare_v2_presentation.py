"""Update the existing authored deck source while retaining its visual design."""
from pathlib import Path

root=Path(__file__).resolve().parents[1]
source=(root/'docs/build_presentation.mjs').read_text(encoding='utf-8')
source=source.replace("const prefix=process.argv[3] ?? 'pilot';", "const prefix='full';\nconst v2=JSON.parse(await fs.readFile(path.join(root,'analysis/improvement_v2/results.json'),'utf8'));\nconst v2Selected=v2.selection.selected;\nconst v2Best=v2.rows.find(r=>r.variant===v2Selected.variant);\nconst v2Names={baseline:'原检查点',robust_aug:'外观增强',robust_mixstyle:'外观增强 + MixStyle'};")
source=source.replace("path.join(root,'.presentation-build',prefix)","path.join(root,'.presentation-build','v2')")
source=source.replace('const fullTiming=[20,45,45,45,50,55,45,65,55,55,65,55]', 'const fullTiming=[20,40,45,45,45,50,45,55,65,65,80,45]')
source=source.replace("'从零训练 U-Net\\n多尺度上下文与边界监督'","'从零训练 U-Net\\n结构对照、外观鲁棒性与官方评测'")
start=source.index('// 9. Classwise result')
end=source.index('for(let i=0;i<presentation.slides.items.length;i++)',start)
source=source[:start]+r'''
// 9. Follow-up methods, 55 seconds.
{
 const s=body('先检查外观敏感性，再增加训练约束','从自己的第 39 轮检查点继续训练，仍只使用 24,080 张指定训练图');
 text(s,'Panel heading','外观增强',60,215,520,45,25,navy,true);
 text(s,'Augmentation','灰度、亮度、对比度与颜色变化\n模糊和降采样\n图像与标签同步裁剪、翻转',60,285,555,205,23);
 text(s,'Panel heading','增加 MixStyle 的对照组',700,215,510,45,25,navy,true);
 text(s,'Feature mixing','在前两层编码特征上混合均值与方差\n统计量只来自训练批次\n推理时关闭，不增加模型参数',700,285,510,205,23);
 text(s,'Selection rule','两组各 12 轮。384 张固定验证图的干净与扰动 Dice 共同选模',60,565,1160,58,23,teal);
 notes(s,['55 秒。第一次官方评测后开展这轮后续实验。原检查点在干净源验证集上很高，但灰度验证只有约68%。增强组检验外观变化是否有帮助，第二组只额外加入MixStyle。选模规则在这两组训练前确定，测试图和分数不进入训练或检查点排序。'],['analysis/improvement_v2/experiment_plan.json','segmentation/robustness.py，train_robust.py','Zhou et al., Domain Generalization with MixStyle, ICLR 2021. https://github.com/KaiyangZhou/mixstyle-release']);
}
// 10. Robustness result, 60 seconds.
{
 const s=body('用同一组图像比较干净与扰动表现','固定 384 张源验证图，四类扰动为灰度、低对比度、暗光与低分辨率');
 table(s,[['模型','干净 Dice (%)','扰动均值 (%)','选模分数 (%)'],...v2.rows.map(r=>[v2Names[r.variant],(100*r.clean).toFixed(2),(100*r.stress).toFixed(2),(100*r.selection_score).toFixed(2)])],60,230,1160,270,[360,270,265,265]);
 text(s,'Selected model',`源验证选择：${v2Names[v2Selected.variant]}，追加第 ${v2Best.epoch} 轮`,60,535,1160,45,23,teal);
 text(s,'Full validation',`完整 6,020 张验证图：Dice ${(100*v2.full_validation.macro_dice).toFixed(2)}%，mIoU ${(100*v2.full_validation.miou).toFixed(2)}%`,60,600,1160,45,21,muted);
 notes(s,['60 秒。每行使用相同的384张图，扰动不会改变语义标签。选模分数为干净Dice与四种扰动平均Dice各占一半，同时限制干净Dice回退不超过1.5个百分点。表内选模与最终全量验证的样本数不同，不能混为一谈。鲁棒性改善是否转化为跨来源性能，下一页由官方评分检验。'],['analysis/improvement_v2/results.json','runs/robust_study_v2/selection.json，full_validation/metrics.json']);
}
// 11. Encoding and official evaluation, 75 seconds.
{
 const s=body('把编码修正与训练结果分开核验','946 张官方测试图，Kaggle Late Submission，所有推理保留原图尺寸');
 const official=v2.official,diag=v2.encoding_diagnostic;
 const rows=[['提交方案','Public Dice','Private Dice'],['原模型，文字说明 F-order',diag.F.public_score.toFixed(5),diag.F.private_score.toFixed(5)],['同一预测，示例代码 C-order',diag.C.public_score.toFixed(5),diag.C.private_score.toFixed(5)],['源验证选出的增强模型，C-order',Number(official.public_score).toFixed(5),Number(official.private_score).toFixed(5)]];
 if(v2.official_d4)rows.push(['同一增强模型 + 固定 D4 推理',Number(v2.official_d4.public_score).toFixed(5),Number(v2.official_d4.private_score).toFixed(5)]);
 table(s,rows,60,225,1160,290,[620,270,270]);
 text(s,'Encoding finding','前两行的像素预测完全相同，得分差来自编码顺序',60,550,1160,44,22,teal);
 text(s,'Training comparison',`固定 C-order 后，训练变化：Public ${(Number(official.public_score)-diag.C.public_score).toFixed(5)}，Private ${(Number(official.private_score)-diag.C.private_score).toFixed(5)}`,60,608,1160,42,20,muted);
 notes(s,['75 秒。比赛说明写列优先，示例代码按行展开。前两行是同一掩码的一次重编码诊断。第二、三行固定推理设置，反映训练变化。第四行只增加8种旋转翻转的预测平均，先在相同384张源验证图上与原推理比较，按预先固定的规则选用。所有这些后续实验都在首次官方反馈之后进行，须如实披露。测试图不参与训练或伪标签。'],['analysis/improvement_v2/encoding_diagnostic_result.json，official_robust_result.json，official_d4_result.json','runs/tta_study_v2/result.json，analysis/improvement_v2/tta_plan.json','下载的 archive/test_segmentation.py','https://www.kaggle.com/competitions/ground-cover-segmentation-challenge-by-duality-ai-lunate-ai/overview']);
}
// 12. Conclusions and limits, 40 seconds.
{
 const s=body('高合成验证分数仍需独立来源检验','报告分别呈现结构对照、外观鲁棒性与提交编码的影响');
 text(s,'Panel heading','本项目交付',60,235,535,48,25,navy,true);
 text(s,'Artifacts','从零训练与复现代码\n四组结构对照和两组鲁棒性训练\n逐轮日志、检查点和官方提交记录\n论文、流程图与十分钟展示稿',60,315,550,265,23);
 text(s,'Panel heading','结论的适用范围',700,235,510,48,25,navy,true);
 text(s,'Limitations','单种子、固定验证划分\n相邻场景可能相关\n后续实验发生在首次官方评测之后\n隐藏测试标签与逐类成绩不可见',700,315,520,265,23);
 notes(s,['40 秒。结构改动在合成验证上的差异很小，外观敏感性和编码一致性也需要检查。完整记录让组员能复查实验，而最终提交前还需填入姓名、学号和实际分工。我们如实披露先做官方评测、再开展后续研究的顺序，不把它称作完全未触碰测试集的一次性基准。'],['report/main_v2.tex，analysis/improvement_v2/results.json']);
}

''' + source[end:]
source=source.replace("execFileSync(process.env.RUNTIME_PYTHON,[path.join(root,'docs/patch_chart_sources.py'),candidatePath,prefix],{stdio:'inherit'});","execFileSync(process.env.RUNTIME_PYTHON,[path.join(root,'docs/patch_chart_sources.py'),candidatePath,'v2'],{stdio:'inherit'});")
source=source.replace('`presentation_${prefix}.pptx`',"'presentation_v2.pptx'")
source=source.replace("...(prefix==='full'?['--require-native-table-slide','12']:[])","'--require-native-table-slide','10','--require-native-table-slide','11'")
source=source.replace("requiredNativeTableOwnerSlides:prefix==='full'?[7,8,12]:[7,8],requiredNativeChartOwnerSlides:prefix==='full'?[3,9,10]:[3,9]", "requiredNativeTableOwnerSlides:[7,8,10,11],requiredNativeChartOwnerSlides:[3]")
(root/'docs/build_presentation_v2.mjs').write_text(source,encoding='utf-8')
print('Prepared v2 presentation builder. It requires completed results.json.')
