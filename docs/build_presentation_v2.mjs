import fs from 'node:fs/promises';
import {readFileSync} from 'node:fs';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {execFileSync} from 'node:child_process';

const root=path.resolve(process.argv[2] ?? '.');
const runtime=process.env.RUNTIME_NODE_MODULES;
const skill=process.env.SLIDES_SKILL_DIR;
if(!runtime || !skill) throw new Error('Set RUNTIME_NODE_MODULES and SLIDES_SKILL_DIR');
const {Presentation,PresentationFile}=await import(pathToFileURL(path.join(runtime,'@oai/artifact-tool/dist/artifact_tool.mjs')).href);
const {makeSpeakerNotesParagraphs,applyPresentationChartFont,finalizePresentation}=await import(pathToFileURL(path.join(skill,'container_tools/artifact_tool_utils.mjs')).href);
const {defineLayoutSlot,fillLayoutSlot,addSlideNumber}=await import(pathToFileURL(path.join(skill,'container_tools/native_layout_slots.mjs')).href);
const prefix='full';
const v2=JSON.parse(await fs.readFile(path.join(root,'analysis/improvement_v2/results.json'),'utf8'));
const v2Selected=v2.selection.selected;
const v2Best=v2.rows.find(r=>r.variant===v2Selected.variant);
const v2Names={baseline:'原检查点',robust_aug:'外观增强',robust_mixstyle:'外观增强 + MixStyle'};
const data=JSON.parse(await fs.readFile(path.join(root,'analysis',`${prefix}_results.json`),'utf8')).results;
const audit=JSON.parse(await fs.readFile(path.join(root,'data/syntheworld/audit.json'),'utf8'));
const tmp=path.join(root,'.presentation-build','v2');await fs.mkdir(tmp,{recursive:true});
const output=path.join(root,'deliverables');await fs.mkdir(output,{recursive:true});
const presentation=Presentation.create({slideSize:{width:1280,height:720}});
const F='Microsoft YaHei', navy='#173947',teal='#1D7D8E',muted='#526774',light='#E9F2F4';
const fontPolicy={basis:'design',families:[F]};
const names=['基线','上下文','边界监督','组合模型'],colors=['#263D56','#247F91','#B96D29','#7957A0'];
const bestIndex=data.reduce((best,r,i)=>r.macro_dice>data[best].macro_dice?i:best,0);
const best=data[bestIndex];
const errorSummary=prefix==='full'?JSON.parse(await fs.readFile(path.join(root,'analysis/error_summary.json'),'utf8')):null;
const bootstrap=prefix==='full'?JSON.parse(await fs.readFile(path.join(root,'analysis/paired_bootstrap.json'),'utf8')):null;
const observations=prefix==='full'?JSON.parse(await fs.readFile(path.join(root,'analysis/qualitative_observations.json'),'utf8')):null;
const classNames={other:'其他',buildings:'建筑物',water:'水体',trees:'树木'};
const confusionPair=errorSummary?.largest_confusion_pair.map(k=>classNames[k]).join('与');
const selectedInterval=bootstrap?.comparisons[best.variant]?.percentile_95_interval_pp ?? [0,0];
const smallSpread=Math.max(...data.map(r=>r.macro_dice))-Math.min(...data.map(r=>r.macro_dice))<.005;
let noteIndex=0;const fullTiming=[20,40,45,45,45,50,45,55,65,65,80,45];
const source='课程指定 SyntheWorld 四类数据集，本项目审计与训练日志';
function text(slide,name,value,x,y,w,h,size=22,color=navy,bold=false){const s=slide.shapes.add({name,geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{style:'solid',fill:'none',width:0}});s.text=value;s.text.style={typeface:F,fontSize:`${size}pt`,color,bold,insets:0,verticalAlignment:'top'};return s;}
function block(slide,value,x,y,w,h,fill=light){const s=slide.shapes.add({geometry:'rect',position:{left:x,top:y,width:w,height:h},fill,line:{style:'solid',fill:'#C5D9DF',width:1}});s.text=value;s.text.style={typeface:F,fontSize:'19pt',color:navy,alignment:'center',verticalAlignment:'middle',insets:10};return s;}
function arrow(slide,a,b){slide.shapes.connect(a,b,{kind:'straight',fromSide:'right',toSide:'left',line:{style:'solid',fill:teal,width:2},tail:{type:'triangle'}});}
function notes(slide,cues,sources=[source]){if(prefix==='full'){cues=[cues[0].replace(/^\d+\s*秒/,`${fullTiming[noteIndex]} 秒`),...cues.slice(1)];}noteIndex++;slide.speakerNotes.text=makeSpeakerNotesParagraphs({cues,sources});}
function image(slide,file,x,y,w,h,fit='contain'){const b=readFileSync(path.join(root,file));const blob=b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength);slide.images.add({blob,contentType:'image/png',fit,position:{left:x,top:y,width:w,height:h}});}
const master=presentation.masters.add('Body master');
const layout=presentation.layouts.add('Research content');layout.setParentLayoutId(master.id);
const titleSlot=defineLayoutSlot(layout,{name:'Title',type:'title',index:0,position:{left:58,top:40,width:1160,height:65},style:{typeface:F,fontSize:'32pt',bold:true,color:navy,insets:0}});
const subtitleSlot=defineLayoutSlot(layout,{name:'Subtitle',type:'subtitle',index:1,position:{left:60,top:117,width:1150,height:68},style:{typeface:F,fontSize:'18pt',color:muted,insets:0}});
const sourceSlot=defineLayoutSlot(layout,{name:'Source',type:'body',index:2,bodySubtitle:true,position:{left:60,top:671,width:1110,height:28},style:{typeface:F,fontSize:'10pt',color:muted,insets:0}});
addSlideNumber(master,{position:{left:1190,top:670,width:38,height:25},style:{typeface:F,fontSize:'10pt',color:muted,insets:0}});
function body(title,subtitle,foot=source){const s=presentation.slides.add({layoutId:layout.id});s.background.fill='#FFFFFF';fillLayoutSlot(s,titleSlot,title);fillLayoutSlot(s,subtitleSlot,subtitle);fillLayoutSlot(s,sourceSlot,foot);return s;}
function table(slide,values,x,y,w,h,widths){const t=slide.tables.add({rows:values.length,columns:values[0].length,left:x,top:y,width:w,height:h,columnWidths:widths,values});t.borders.assign({style:'solid',fill:'#D2E0E4',width:1});for(let r=0;r<values.length;r++){t.rows[r].height=h/values.length;for(let c=0;c<values[0].length;c++){let cell=t.getCell(r,c);cell.fill=r===0?navy:r%2?'#F1F6F7':'#FFFFFF';cell.text.style={typeface:F,fontSize:'18pt',color:r===0?'#FFFFFF':navy,bold:r===0,alignment:c===0?'left':'right',verticalAlignment:'middle',insets:12};}}return t;}
function chartFont(c){applyPresentationChartFont(c,{fontFamily:F});c.xAxis.textStyle={typeface:F,fontSize:'16pt',color:muted};c.yAxis.textStyle={typeface:F,fontSize:'14pt',color:muted};}

// 1. Cover, 20 seconds.
{
 const s=presentation.slides.add();s.background.fill=navy;
 image(s,'data/syntheworld/val/part-000/images/512-1/0000000004-1.png',640,0,640,720,'cover');
 text(s,'Title','航拍图像\n地表覆盖分割',58,173,530,205,42,'#FFFFFF',true);
 text(s,'Subtitle','从零训练 U-Net\n结构对照、外观鲁棒性与官方评测',60,415,520,112,22,'#C9E4E8');
 text(s,'Authors','姓名／学号：________________',60,579,535,40,17,'#C9E4E8');
 const d=text(s,'Date','计算机视觉课程项目  2026',60,637,520,35,15,'#C9E4E8');d.text.italic=true;
 notes(s,['20 秒。我们研究在禁止使用预训练权重的条件下，如何把航拍图像分成四种地物，并用对照实验检查上下文和边界监督的作用。'],['封面图：课程指定数据集验证样本 512-1/0000000004-1，CC BY-NC 4.0。https://huggingface.co/datasets/emiliiia/SyntheWorld-Ground-Cover-4Class']);
}
// 2. Task, 55 seconds.
{
 const s=body('任务：为每一个像素预测地物类别','输入 RGB 航拍图，输出与原图同尺寸的四类掩码');
 image(s,'data/syntheworld/val/part-000/images/512-1/0000000004-1.png',60,225,395,350);
 image(s,'docs/figures/example_ground_truth.png',485,225,395,350);
 text(s,'Panel heading','输入图像',60,190,350,35,20,navy,true);text(s,'Panel heading','标注掩码',485,190,350,35,20,navy,true);
 text(s,'Classes','0  其他\n1  建筑物\n2  水体\n3  树木',930,245,260,240,25);
 text(s,'Ignore','255 为忽略区域\n不计入损失和指标',930,520,270,95,17,muted);
 notes(s,['55 秒。语义分割要回答每个位置是什么类别。彩色掩码仅用于展示，实际训练读的是单通道整数标签。强调掩码必须用最近邻缩放。']);
}
// 3. Data, 60 seconds.
{
 const s=body('水体只占约 1.5% 的训练像素','课程数据划分：24,080 张训练图，6,020 张验证图，分辨率 512 × 512');
 const cats=['其他','建筑物','水体','树木'];
 const series=Object.entries(audit.splits).filter(([k])=>k==='train').map(([k,v],i)=>({name:k==='train'?'训练集':'验证集',values:v.class_pixels.map(n=>Number((n/v.class_pixels.reduce((a,b)=>a+b,0)).toFixed(10))),valuesFormatCode:'0.00%',fill:colors[i]}));
 const c=s.charts.add('bar',{position:{left:50,top:215,width:815,height:400},categories:cats,series,barOptions:{direction:'column',grouping:'clustered'},hasLegend:false,legend:{position:'top',textStyle:{typeface:F,fontSize:'15pt'}},dataLabels:{showValue:true,showLegendKey:false,showCategoryName:false,showSeriesName:false,showPercent:false,showBubbleSize:false,numberFormatCode:'0.00%',numberFormatSourceLinked:false,position:'outEnd',textStyle:{typeface:F,fontSize:'12pt'}},yAxis:{min:0,max:.5,numberFormatCode:'0%',majorGridlines:{style:'solid',fill:'#E2EAED',width:1}}});chartFont(c);
 text(s,'Audit','已检查全部图像与标签\n\n跨划分完全重复图像：0\n\n相近场景仍可能相关',915,255,315,240,21);
 text(s,'Metric implication','逐类检查 Dice\n关注少数类表现',915,535,300,90,21,teal,true);
 notes(s,['60 秒。像素比例来自全量审计，分母排除 255。水体很少，模型即使漏掉水体也可能保持较高像素准确率。完全重复检查通过不等于排除了所有相邻场景相关性。'],['data/syntheworld/audit.json，class_pixels 数组，按各划分有效像素总数归一化']);
}
// 4. Pipeline, 60 seconds.
{
 const s=body('把训练、验证与最终测试分开','所有参数随机初始化，测试图像只进入冻结模型后的推理流程');
 const a=block(s,'指定数据\n版本与校验',60,260,210,110),b=block(s,'训练划分\n增强与优化',350,260,230,110),c=block(s,'验证划分\n评测与选模',660,260,230,110),d=block(s,'冻结模型\n保存权重',970,260,245,110);arrow(s,a,b);arrow(s,b,c);arrow(s,c,d);
 const e=block(s,'官方测试图像',660,475,230,100),f=block(s,'原尺寸预测\nCSV 编码检查',970,475,245,100);arrow(s,e,f);s.shapes.connect(d,f,{kind:'straight',fromSide:'bottom',toSide:'top',line:{style:'solid',fill:teal,width:2},tail:{type:'triangle'}});
 text(s,'Data isolation','训练不读取测试集\n验证不做随机增强',65,470,430,110,23,teal);
 notes(s,['60 秒。训练集用于梯度，验证集用于选择检查点。官方测试集在模型和推理方案固定后使用。下载底模这一步不需要，因为课程明确禁止预训练模型。']);
}
// 5. Architecture, 65 seconds.
{
 const s=body('U-Net 用跳跃连接恢复空间细节','卷积、GroupNorm 与 ReLU，双线性上采样，全部权重随机初始化');
 const a=block(s,'RGB\n输入',60,290,145,100),b=block(s,'编码器\n五级特征',270,290,210,100),c=block(s,'瓶颈\n上下文模块',545,290,210,100),d=block(s,'解码器\n逐级融合',820,290,210,100),e=block(s,'四类\nLogits',1090,290,145,100);arrow(s,a,b);arrow(s,b,c);arrow(s,c,d);arrow(s,d,e);
 const skip=block(s,'同尺度跳跃连接',380,200,500,55,'#D8ECEF');s.shapes.connect(b,skip,{fromSide:'top',toSide:'left',kind:'elbow',line:{style:'solid',fill:teal,width:2}});s.shapes.connect(skip,d,{fromSide:'right',toSide:'top',kind:'elbow',line:{style:'solid',fill:teal,width:2},tail:{type:'triangle'}});
 text(s,'Width','正式配置通道数：32、64、128、256、512',90,465,1110,60,25);
 text(s,'Output','辅助边界头只在训练时提供额外监督',90,560,1110,60,23,muted);
 notes(s,['65 秒。编码器扩大感受野，解码器恢复分辨率。跳跃连接带回较高分辨率的细节。该实现参考 U-Net 结构，并使用 GroupNorm 适应较小 batch。'],['segmentation/model.py','Ronneberger et al., U-Net, MICCAI 2015. https://arxiv.org/abs/1505.04597']);
}
// 6. Methods, 70 seconds.
{
 const s=body('分别检验多尺度上下文和边界监督','两个模块可独立开关，实验检验各自作用及组合效果');
 text(s,'Panel heading','多尺度上下文',60,220,530,50,25,navy,true);
 text(s,'Context','瓶颈并行空洞卷积\n膨胀率 1、2、4、8\n拼接后投影并残差相加',60,300,530,200,24);
 text(s,'Context effect','假设：更大的上下文有助于区分类似纹理',60,545,530,90,20,teal);
 text(s,'Panel heading','辅助边界监督',700,220,510,50,25,navy,true);
 text(s,'Boundary','从类别标注提取四邻域边界\n共享解码特征预测边界\n忽略无效像素附近区域',700,300,510,200,24);
 text(s,'Loss','L = 0.5 CE + 0.5 Dice + 0.2 边界 BCE',700,545,510,90,20,teal);
 notes(s,['70 秒。上下文模块增加参数，报告要同时给出参数量，不能把差异只归因于感受野。边界标签直接从已有标注生成，不额外人工标注。0.2 项只在边界变体启用，效果必须通过实验验证。'],['segmentation/model.py，segmentation/losses.py','Chen et al., DeepLab. https://arxiv.org/abs/1606.00915']);
}
// 7. Experiment design, 55 seconds.
{
 const s=body('四组对照共享同一训练与评测协议',prefix==='pilot'?'当前展示五轮试跑，全量实验单独汇报，避免混用不同规模结果':'四组全量实验使用相同数据、种子、增强与训练轮数');
 table(s,[['模型','上下文','边界监督'],['基线','关闭','关闭'],['上下文','开启','关闭'],['边界监督','关闭','开启'],['组合模型','开启','开启']],60,230,665,355,[305,180,180]);
 const cfg=prefix==='pilot'?'试跑：512 / 128 张\n256 像素，宽度 16\n5 epochs，seed 42':'全量：24,080 / 6,020 张\n512 像素，宽度 32\n40 epochs，seed 42';
 text(s,'Configuration',cfg,790,240,420,185,23);
 text(s,'Optimization','AdamW，学习率 3e-4\n验证 macro Dice 选模\n保存每轮指标和断点',790,462,420,160,22,teal);
 notes(s,[prefix==='pilot'?'55 秒。四组是两因素消融。保持主要训练条件一致，按各自最佳验证 Dice 检查点评估。试跑只检查流程和短期学习行为，不能据此宣称完整方法优越。':'45 秒。四组使用完整训练与验证划分，统一种子和40轮预算。分别按最佳验证 Dice 选择检查点，模块效果与参数量、训练代价一起讨论。'],['configs/*.yaml，runs/'+prefix+'_*/config.json，evaluation/metrics.json']);
}
// 8. Measured table, 65 seconds.
{
 const s=body(prefix==='pilot'?'试跑结果：组合模型没有带来稳定提升':smallSpread?'四组模型的验证 Dice 接近':`${names[bestIndex]}取得最高验证 Dice`,prefix==='pilot'?'512 张训练，128 张验证，5 轮，表中全部为合成验证集实测值':'6,020 张合成验证图，单种子结果，不能当作官方测试成绩');
 table(s,[['模型','Dice (%)','mIoU (%)','水体 Dice (%)','边界 F1 (%)'],...data.map((r,i)=>[names[i],(100*r.macro_dice).toFixed(2),(100*r.miou).toFixed(2),(100*r.water_dice).toFixed(2),(100*r.boundary_f1).toFixed(2)])],60,225,1160,330,[240,220,220,240,240]);
 text(s,'Interpretation',prefix==='pilot'?'边界监督的整体 Dice 较高，但边界 F1 未超过基线':`本次最高 Dice 比基线高 ${(100*(best.macro_dice-data[0].macro_dice)).toFixed(3)} 个百分点`,60,592,1160,50,23,teal);
 notes(s,[prefix==='pilot'?'65 秒。读结果时区分不同指标。试跑中边界监督相比基线的宏 Dice 高 4.44 个百分点，但单种子短程实验不支持统计显著性结论。比较时同时关注水体这一少数类别。':`65 秒。最高验证 Dice 来自${names[bestIndex]}，相对基线差 ${(100*(best.macro_dice-data[0].macro_dice)).toFixed(3)} 个百分点。对固定检查点做2,000次配对图像重采样，差值95%百分位区间为 [${selectedInterval.map(v=>v.toFixed(3)).join(', ')}] 个百分点。这个区间不包含训练种子、选模或相关场景的不确定性，不能证明跨种子稳定优势。边界 F1 和语义质量分别解读。`],['analysis/'+prefix+'_results.json，evaluate.py 全局有效像素混淆矩阵，边界容差为 2 像素',...(prefix==='full'?['analysis/paired_bootstrap.json，固定检查点的条件性描述区间']:[])]);
}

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

for(let i=0;i<presentation.slides.items.length;i++){
 const blob=await presentation.export({slide:presentation.slides.items[i],format:'png',scale:1});
 await fs.writeFile(path.join(tmp,`slide-${i+1}.png`),new Uint8Array(await blob.arrayBuffer()));
}
const candidatePath=path.join(tmp,'candidate.pptx');await(await PresentationFile.exportPptx(presentation)).save(candidatePath);
execFileSync(process.env.RUNTIME_PYTHON,[path.join(root,'docs/patch_chart_sources.py'),candidatePath,'v2'],{stdio:'inherit'});
const finalPath=path.join(output,'presentation_v2.pptx');
const result=await finalizePresentation({workspaceDir:root,candidatePath,finalPath,
 pythonExecutable:process.env.RUNTIME_PYTHON,
 integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),
 layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),
 layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--require-native-table-slide','7','--require-native-table-slide','8','--require-native-table-slide','10','--require-native-table-slide','11'],
 requiredNativeTableOwnerSlides:[7,8,10,11],requiredNativeChartOwnerSlides:[3],nativeChartContracts:['3:1:percent-distribution'],
 materializeLiteralChartWorkbooks:true,
 fontPolicy,verifyArtifactToolImport:true,
 receiptPath:path.join(tmp,'validation.json')});
await fs.writeFile(path.join(tmp,'result.json'),JSON.stringify(result,null,2));
console.log(JSON.stringify({finalPath,slides:presentation.slides.items.length,result}));

