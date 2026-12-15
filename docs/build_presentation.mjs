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
const prefix=process.argv[3] ?? 'pilot';
const data=JSON.parse(await fs.readFile(path.join(root,'analysis',`${prefix}_results.json`),'utf8')).results;
const audit=JSON.parse(await fs.readFile(path.join(root,'data/syntheworld/audit.json'),'utf8'));
const tmp=path.join(root,'.presentation-build',prefix);await fs.mkdir(tmp,{recursive:true});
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
let noteIndex=0;const fullTiming=[20,45,45,45,50,55,45,65,55,55,65,55];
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
 text(s,'Subtitle','从零训练 U-Net\n多尺度上下文与边界监督',60,415,520,112,22,'#C9E4E8');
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
// 9. Classwise result, 70 seconds.
{
 const s=body(prefix==='pilot'?'整体准确率可能掩盖少数类别失败':`${confusionPair}之间的混淆占主要误差`,prefix==='pilot'?'试跑组合模型：像素准确率 74.78%，水体 Dice 仅 0.64%':`选中模型：两类双向混淆占全部错误像素的 ${(100*errorSummary.fraction_of_errors).toFixed(1)}%`);
 const c=s.charts.add('bar',{position:{left:50,top:225,width:1160,height:400},categories:['其他','建筑物','水体','树木'],series:data.map((r,i)=>({name:names[i],values:['other','buildings','water','trees'].map(k=>Number(r[k+'_dice'].toFixed(10))),valuesFormatCode:'0%',fill:colors[i]})),barOptions:{direction:'column',grouping:'clustered'},hasLegend:true,legend:{position:'top',textStyle:{typeface:F,fontSize:'15pt'}},yAxis:{min:0,max:1,numberFormatCode:'0%',majorGridlines:{style:'solid',fill:'#E2EAED',width:1}},dataLabels:{showValue:false}});chartFont(c);
 notes(s,[prefix==='pilot'?'70 秒。组合模型在其余类别仍有一定表现，但几乎没有识别水体。可能与短程优化和类别不平衡有关，目前不能确定因果。后续用完整训练曲线检查它是否恢复学习水体，再讨论改进方向。':`55 秒。图中比较四组的每个类别。水体只占约1.5%的像素，但选中模型水体 Dice 达到 ${(100*best.water_dice).toFixed(2)}%。主要剩余误差是${confusionPair}之间的双向混淆，占所有误分类有效像素的 ${(100*errorSummary.fraction_of_errors).toFixed(2)}%。因此，当前失败不能仅用少数类别学习不足来解释，这个统计也不证明具体视觉成因。`],['analysis/'+prefix+'_results.json，逐类 Dice',...(prefix==='full'?['analysis/error_summary.json，全局混淆矩阵']:[])]);
}
if(prefix==='full'){
 const entries=await Promise.all(data.map(async r=>(await fs.readFile(path.join(root,'runs',`full_${r.variant}`,'epochs.jsonl'),'utf8')).trim().split('\n').map(JSON.parse)));
 const ymin=Math.max(0,Math.floor((Math.min(...entries.flatMap(e=>e.map(v=>v.validation.macro_dice)))-.03)*10)/10);
 const s=body('训练曲线显示收敛过程与验证波动',`横轴为 epoch，按验证 Dice 选择检查点；纵轴从 ${(ymin*100).toFixed(0)}% 开始`);
 const c=s.charts.add('line',{position:{left:50,top:220,width:1160,height:405},categories:entries[0].map(e=>String(e.epoch)),series:entries.map((e,i)=>({name:names[i],values:e.map(v=>Number(v.validation.macro_dice.toFixed(10))),valuesFormatCode:'0.0%',line:{style:'solid',fill:colors[i],width:2.5}})),lineOptions:{smooth:false},hasLegend:true,legend:{position:'top',textStyle:{typeface:F,fontSize:'15pt'}},yAxis:{min:ymin,max:1,numberFormatCode:'0%',majorGridlines:{style:'solid',fill:'#E2EAED',width:1}}});chartFont(c);
 c.xAxis.tickLabelInterval=5;
 notes(s,[`55 秒。曲线来自每轮完整验证。${names[bestIndex]}选中的检查点在第 ${best.best_epoch} 轮。比较收敛趋势时区分训练早期差异和最终差异，不能只凭一轮成绩排序。`],['runs/full_*/epochs.jsonl，validation.macro_dice']);
 const diagnosis=JSON.parse(await fs.readFile(path.join(root,'runs',`full_${best.variant}`,'diagnostics/diagnostics.json'),'utf8'));
 const failure=diagnosis.selected_panels.find(p=>p.selection==='worst_macro_dice');
 if(observations.variant!==best.variant || observations.worst_macro_dice_id!==failure.id || !observations.presentation_failure_observation_zh) throw new Error('Reviewed failure observation must match the selected model and case');
 const s2=body('最差验证样本用于定位失败模式','刻意选择最低 Dice 样本做错误诊断，不代表平均表现，红色表示预测错误');
 image(s2,`runs/full_${best.variant}/diagnostics/worst_macro_dice.png`,60,235,1160,330);
 text(s2,'Diagnostic caption',`样本 ${failure.id}：macro Dice ${(100*failure.macro_dice).toFixed(2)}%，像素准确率 ${(100*failure.pixel_accuracy).toFixed(2)}%\n真值无水体，误报 ${observations.false_positive_water_pixels} 个水体像素，使该类 Dice 为 0 并计入宏平均`,60,580,1160,78,18,muted);
 notes(s2,[`65 秒。依次看输入、真值、预测和红色错误区域。${observations.presentation_failure_observation_zh} 该案例由最低验证 Dice 规则选出，选择依据可复查，它不能代替整体指标，也不来自官方测试集。`],[`runs/full_${best.variant}/diagnostics/diagnostics.json，per_image.csv`,'analysis/qualitative_observations.json']);
}
// 10. Reproducibility and limitations, 60 seconds. Total 10 minutes.
{
 const s=body(prefix==='full'?'研究结论与局限':'提交材料应让每个结论都能复查',prefix==='full'?'验证得分接近，比较模型时还需考虑参数量':'代码、检查点、日志、论文和流程图使用同一套实验记录');
 text(s,'Panel heading',prefix==='full'?'验证表现与模型规模':'复现与交付',60,235,550,50,25,navy,true);
 if(prefix==='full'){
   const comparison=data.find(r=>r.variant===(best.variant==='boundary'?'baseline':'boundary'));
   const comparisonIndex=data.indexOf(comparison);
   table(s,[['模型','Dice (%)','参数 (M)'],[names[bestIndex],(100*best.macro_dice).toFixed(2),(best.parameters/1e6).toFixed(2)],[names[comparisonIndex],(100*comparison.macro_dice).toFixed(2),(comparison.parameters/1e6).toFixed(2)]],60,320,550,220,[190,180,180]);
   text(s,'Comparison detail',`验证 Dice 差：${(100*(best.macro_dice-comparison.macro_dice)).toFixed(3)} 个百分点`,60,575,550,55,21,teal);
 } else {
   text(s,'Artifacts','固定数据版本与清单哈希\n保存最佳和最新检查点\n记录每轮 loss 与验证指标\n预测 CSV 逐像素回解检查',60,320,535,260,24);
 }
 text(s,'Panel heading','结论的适用范围',700,235,510,50,25,navy,true);
 text(s,'Limitations','仅在合成验证集上评测\n训练只有一个随机种子\n未测量官方测试成绩\n相近场景仍可能相关',700,320,510,260,24);
 notes(s,[prefix==='full'?`55 秒。本次验证按未舍入的 Dice 选择${names[bestIndex]}。表中同时展示较简单方案，参数代价应与很小的得分差异一起判断。单次实验不能证明稳定排序，后续应检查不同种子和独立来源数据。代码、检查点和全部训练日志可用于复查。`:'60 秒。最后说明复现路径和研究边界。当前可核查的数字来自合成验证集。真实航拍上的泛化需要官方隐藏标签评测。姓名、学号及实际分工由组员在提交前填写。'],['analysis/'+prefix+'_results.json，表中保留两位小数，选模使用未舍入Dice','README.md，report/main.tex，docs/workflow.mmd，submission.py']);
}

for(let i=0;i<presentation.slides.items.length;i++){
 const blob=await presentation.export({slide:presentation.slides.items[i],format:'png',scale:1});
 await fs.writeFile(path.join(tmp,`slide-${i+1}.png`),new Uint8Array(await blob.arrayBuffer()));
}
const candidatePath=path.join(tmp,'candidate.pptx');await(await PresentationFile.exportPptx(presentation)).save(candidatePath);
execFileSync(process.env.RUNTIME_PYTHON,[path.join(root,'docs/patch_chart_sources.py'),candidatePath,prefix],{stdio:'inherit'});
const finalPath=path.join(output,`presentation_${prefix}.pptx`);
const result=await finalizePresentation({workspaceDir:root,candidatePath,finalPath,
 pythonExecutable:process.env.RUNTIME_PYTHON,
 integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),
 layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),
 layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--require-native-table-slide','7','--require-native-table-slide','8',...(prefix==='full'?['--require-native-table-slide','12']:[])],
 requiredNativeTableOwnerSlides:prefix==='full'?[7,8,12]:[7,8],requiredNativeChartOwnerSlides:prefix==='full'?[3,9,10]:[3,9],nativeChartContracts:['3:1:percent-distribution'],
 materializeLiteralChartWorkbooks:true,
 fontPolicy,verifyArtifactToolImport:true,
 receiptPath:path.join(tmp,'validation.json')});
await fs.writeFile(path.join(tmp,'result.json'),JSON.stringify(result,null,2));
console.log(JSON.stringify({finalPath,slides:presentation.slides.items.length,result}));

