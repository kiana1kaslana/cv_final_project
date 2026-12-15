"""Chinese project walkthrough and submission instructions with editable source."""
from pathlib import Path
import json
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
from reportlab.platypus import Paragraph
from reportlab.lib.styles import ParagraphStyle

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'deliverables';OUT.mkdir(exist_ok=True)
pdfmetrics.registerFont(TTFont('Chinese','C:/Windows/Fonts/msyh.ttc',subfontIndex=0))
pdfmetrics.registerFont(TTFont('ChineseBold','C:/Windows/Fonts/msyhbd.ttc',subfontIndex=0))
W,H=A4;NAVY=HexColor('#173947');TEAL=HexColor('#1D7D8E');GRAY=HexColor('#526774')
c=canvas.Canvas(str(OUT/'项目说明与复现指南.pdf'),pagesize=A4)
c.setTitle('航拍地表覆盖分割：项目说明与复现指南')
styles={
 'body':ParagraphStyle('body',fontName='Chinese',fontSize=10.5,leading=18,textColor=NAVY,wordWrap='CJK'),
 'small':ParagraphStyle('small',fontName='Chinese',fontSize=9,leading=15,textColor=GRAY,wordWrap='CJK'),
 'code':ParagraphStyle('code',fontName='Courier',fontSize=8.2,leading=13,textColor=NAVY,wordWrap='CJK'),
}
y=0
def page(title,subtitle,n):
 global y
 c.setFillColor(NAVY);c.setFont('ChineseBold',22);c.drawString(43,H-62,title)
 c.setFillColor(GRAY);c.setFont('Chinese',10);c.drawString(44,H-87,subtitle)
 c.setFont('Chinese',8);c.drawString(44,27,'计算机视觉课程项目  /  代码与实验记录见 ground_cover_project')
 c.drawRightString(W-44,27,str(n));y=H-117
def heading(text):
 global y
 y-=8;c.setFillColor(TEAL);c.setFont('ChineseBold',13);c.drawString(44,y,text);y-=24
def para(text,style='body'):
 global y
 p=Paragraph(text,styles[style]);_,height=p.wrap(W-88,1000)
 if y-height<48:raise RuntimeError('Page overflow')
 p.drawOn(c,44,y-height);y-=height+10
def code(lines):
 para('<br/>'.join(lines), 'code')

page('这个项目要完成什么','输入一张航拍图，给每个像素分配地物类别',1)
para('任务是四类图像语义分割：其他 0、建筑物 1、水体 2、树木 3。模型输出一张与原图同尺寸的类别掩码。彩色图用于展示，真正参与训练和提交的是类别编号。255 表示忽略区域。')
heading('课程规则决定了模型怎么来')
para('本项目不下载底模，也不加载 ImageNet、SegFormer 或其他预训练权重。U-Net 是网络结构，代码创建结构后用随机数初始化参数，再从老师指定的数据学习。安装 PyTorch 等软件库不等于使用预训练模型。')
heading('完整流程')
steps=[('1','下载与校验','固定数据版本，检查 SHA256'),('2','数据审计','配对、类别编号、划分与重复图像'),('3','从零训练','增强、前向计算、损失和反向传播'),('4','验证与比较','四组对照，以验证 Dice 选择权重'),('5','冻结后推理','官方测试仅做预测与编码'),('6','整理交付','代码、checkpoint、日志、论文、展示')]
for number,title,desc in steps:
 c.setFillColor(TEAL);c.circle(57,y-16,12,fill=1,stroke=0)
 c.setFillColor(HexColor('#FFFFFF'));c.setFont('ChineseBold',11);c.drawCentredString(57,y-20,number)
 c.setFillColor(NAVY);c.setFont('ChineseBold',11);c.drawString(81,y-13,title)
 c.setFont('Chinese',9.5);c.setFillColor(GRAY);c.drawString(81,y-31,desc)
 y-=58
para('训练集用于更新参数；验证集用于选模；测试集不参与训练、伪标签生成或参数选择。', 'small')
c.showPage()

page('数据下载与环境搭建','服务器使用 RTX4090 24GB，数据盘使用压缩分卷直接读取',2)
heading('数据是什么，下载到哪里')
para('老师指定数据包含 24,080 张训练图和 6,020 张验证图，均为 512 × 512。完整 PNG 文件约 24.34GB，20GB 数据盘不能全部解压。服务器保留约 15.8GB 的原始 ZIP，训练时按样本读取和解码，图像像素与原始 PNG 相同。')
para('数据源：huggingface.co/datasets/emiliiia/SyntheWorld-Ground-Cover-4Class<br/>固定版本：809a459b5cdff5b73586d15b93bd26682a7d71eb','small')
heading('首次安装')
code(['python -m venv .venv','source .venv/bin/activate','pip install -r requirements.txt','python -c "import torch; print(torch.cuda.is_available())"'])
para('PyTorch 的 CUDA 版本须与驱动兼容。当前服务器独立虚拟环境继承已有 CUDA PyTorch，绘图依赖单独安装，不改动其他项目。','small')
heading('空间充足时，下载并解压全量数据')
code(['python prepare_data.py --root data/syntheworld \\','  --train-shards 24 --val-shards 6 --discard-zips','python audit_data.py --root data/syntheworld'])
heading('20GB 数据盘的处理')
para('stage_parallel_data.py 自动取得固定版本的 README.md、class_map.json、pairs.csv 和 SHA256SUMS，再下载压缩分卷。最多四个并发，逐个校验，保留 2GiB 余量。下载完成才生成完整训练／验证清单。')
code(['python stage_parallel_data.py \\','  --root /data/ground_cover/syntheworld --workers 4','python audit_data.py --root /data/ground_cover/syntheworld'])
para('数据许可为 CC BY-NC 4.0。交付包不重复打包整套数据，而提供来源、版本和下载脚本。','small')
c.showPage()

page('怎么训练、怎么比较','重点是方法与对照实验，不是大量尝试学习率',3)
heading('训练每一步在做什么')
para('读取一批图像与标注，对二者同步翻转、旋转和裁剪。模型前向计算四类分数，损失函数比较预测与真值。反向传播得到参数梯度，AdamW 更新权重。每一轮结束后在验证集上评测，保存日志和检查点。')
para('主损失为 0.5 × 交叉熵 + 0.5 × soft Dice。交叉熵约束像素分类，Dice 衡量类别区域重叠。边界变体额外加入 0.2 × 边界 BCE。验证集不做随机增强，也不更新参数。')
heading('四组方法')
para('基线：随机初始化 U-Net。<br/>上下文组：加入膨胀率 1、2、4、8 的并行空洞卷积。<br/>边界组：利用标注中的类别交界生成辅助监督。<br/>组合组：同时启用两个模块。')
heading('正式训练命令')
code(['python run_full_experiments.py \\','  --data-root /data/ground_cover/syntheworld \\','  --epochs 40 --batch-size 4 --workers 6'])
para('脚本要求全量审计通过，再顺序训练四组模型。每组记录 config.json、environment.json、epochs.jsonl、metrics.csv、best.pt 和 last.pt。以验证 macro Dice 选 best.pt。训练中的 train 指标受增强影响。','small')
heading('恢复中断的实验')
code(['python train.py --config configs/baseline.yaml \\','  --data-root /data/ground_cover/syntheworld \\','  --output runs/full_baseline --workers 6 \\','  --resume runs/full_baseline/last.pt'])
para('恢复必须保持原配置、数据清单和输出目录一致。检查点包含模型、优化器、学习率调度器、混合精度状态与随机数状态。','small')
c.showPage()

page('评测、预测与最终提交','本地合成验证分数和 Kaggle 官方分数分别记录',4)
heading('搭建本地评测系统')
para('先累计所有有效像素的 4 × 4 混淆矩阵。逐类 IoU = TP / (TP + FP + FN)，逐类 Dice = 2TP / (2TP + FP + FN)，再对四类取平均。同时保存像素准确率、逐类分数和容差为 2 像素的边界 F1。水体仅占约 1.5%，所以不能只看准确率。')
code(['python evaluate.py --checkpoint runs/full_baseline/best.pt \\','  --data-root /data/ground_cover/syntheworld \\','  --output runs/full_baseline/evaluation','python plot_logs.py runs/full_baseline'])
heading('冻结模型后生成预测文件')
code(['python predict.py --checkpoint runs/full_baseline/best.pt \\','  --input /path/to/test/images --output predictions','python submission.py --predictions predictions \\','  --output submission.csv'])
para('比赛 CSV 为 id,class,predicted，每图四行。RLE 按列展开，从 1 开始计数。程序将编码解回掩码，检查逐像素一致。若有官方 sample submission，增加 --sample-submission 参数核对全部行 ID 和顺序。官方数据下载目前需要平台账号访问。','small')
heading('提交清单')
para('1. 最终代码和检查点。<br/>2. 训练日志：每轮训练／验证结果、损失曲线和配置。<br/>3. CVPR2027 双栏论文 PDF，正文不超过 8 页，参考文献不计入。<br/>4. 小组展示约 10 分钟，按课程安排进行。')
heading('填写并核对')
para('姓名：________________　学号：________________<br/>实际分工：____________________________________<br/>组名不另设。正式提交前确认报告里的每个数值对应已完成的实验，不把五轮试跑或本地验证成绩写成官方测试成绩。')
c.showPage()

page('官方测试数据：账号授权后再接入','当前状态：尚无 Kaggle 账号，未下载官方测试包，也没有官方比赛成绩',5)
heading('账号与比赛访问')
para('由小组成员在 Kaggle 注册并登录，完成站点要求的账号验证。进入本项目的比赛页面，阅读规则，并按页面提示取得数据访问权限。账号注册、验证码和条款确认由账号持有人完成。')
para('<link href="https://www.kaggle.com/competitions/ground-cover-segmentation-challenge-by-duality-ai-lunate-ai/data" color="#1D7D8E">打开本项目的 Kaggle 比赛 Data 页面</link>','small')
heading('下载方式')
para('可以从比赛 Data 页面下载。也可使用已授权的官方 Kaggle CLI，先查看文件清单，再把数据放进独立目录。当前 CLI 支持 kaggle auth login；安装与认证步骤以官方文档为准。')
code(['COMPETITION=ground-cover-segmentation-challenge-by-duality-ai-lunate-ai',
      'kaggle competitions files "$COMPETITION"',
      'kaggle competitions download "$COMPETITION" -p official_test_download'])
heading('拿到数据后的处理顺序')
para('1. 保留下载文件，记录 SHA256，并核对实际目录和官方样例。<br/>2. 仅将测试 RGB 图像目录交给 predict.py；不加入训练或验证清单。<br/>3. 使用已按本地验证结果选定的模型生成原尺寸掩码。<br/>4. 生成 CSV，核对完整图像 ID、尺寸、类别和 RLE 回解。<br/>5. 登录后确认平台是否仍开放提交；开放情况和课程补充要求决定最后的评测方式。')
para('最终包中的 selected_model.pt 是较小的推理文件，权重与选定完整检查点逐张量一致。将预测命令的 --checkpoint 改为它的实际路径即可；续训使用完整 last.pt。','small')
heading('结果记录')
para('没有拿到官方评分时，official_score 保持空值。报告中的合成验证 Dice 不替代官方得分。真实执行状态记录在 official_test_status.json。')
para('依据：<link href="https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md" color="#1D7D8E">Kaggle 官方认证文档</link>；<link href="https://github.com/Kaggle/kaggle-cli/blob/main/docs/competitions.md" color="#1D7D8E">比赛文件与下载命令文档</link>。核对日期：2026-12-10。','small')
c.save()
print(OUT/'项目说明与复现指南.pdf')
