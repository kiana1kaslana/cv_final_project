"""Update the local reproduction guide and flowchart without inventing results."""
from pathlib import Path

root=Path(__file__).resolve().parents[1]
text=(root/'docs/build_user_guide.py').read_text(encoding='utf-8')
text=text.replace("OUT/'项目说明与复现指南.pdf'","OUT/'项目说明与复现指南_v2.pdf'")
text=text.replace('python submission.py --predictions predictions','python submission_reference.py --predictions predictions')
text=text.replace("'  --output submission.csv'","'  --output submission.csv --order C'")
old='比赛 CSV 为 id,class,predicted，每图四行。RLE 按列展开，从 1 开始计数。程序将编码解回掩码，检查逐像素一致。若有官方 sample submission，增加 --sample-submission 参数核对全部行 ID 和顺序。官方数据下载目前需要平台账号访问。'
new='比赛 CSV 为 id,class,predicted，每图四行。最终按下载示例代码的 C-order（逐行）展开，从 1 开始计数，空类别写一个空格。比赛文字说明写 F-order，与代码不一致。一次相同掩码的重编码诊断显示 C-order 得分更高。编码修正和训练效果分别记录。'
assert old in text
text=text.replace(old,new)
start=text.index("page('官方测试数据：账号授权后再接入'")
end=text.index('c.save()',start)
text=text[:start]+'''page('后续增强训练与官方评测','代码与原始记录保留了初始实验和后续实验的区别',5)
heading('后续训练的目标')
para('原模型在完整合成验证集的 Dice 约为97.15%，但官方跨来源表现明显较低。我们继续自己的随机初始化训练检查点，分别检验外观增强和外观增强加 MixStyle。仍只用原24,080张训练图，不下载预训练底模，也不使用测试图训练或制作伪标签。')
code(['python train_robust.py --data-root /path/to/syntheworld \\\\',
      '  --initial runs/full_combined/best.pt \\\\',
      '  --output runs/repro_robust_aug --variant robust_aug --epochs 12',
      '# Run robust_mixstyle separately with the same settings.'])
heading('如何选模型')
para('两组各12轮。固定384张源验证图，分别测干净、灰度、低对比度、暗光和低分辨率版本。干净Dice与四种扰动平均Dice各占选模分数的一半，且干净Dice回退不超过1.5个百分点。选中模型后再评测全部6,020张验证图。测试成绩不参与这一排序。')
heading('已经确认的编码问题')
para('原第39轮模型的同一批预测：F-order 的 Public / Private 为 0.24786 / 0.24979，示例代码 C-order 为 0.42751 / 0.43810，属于编码修正。外观增强模型为 0.46405 / 0.49317；固定D4推理后为 0.51390 / 0.53034。D4先由源验证选定，8种旋转翻转后逆变换并平均概率，代码为predict_d4.py，实际成绩记录在official_d4_result.json。')
heading('不占用鼠标的提交方式')
para('通过 Kaggle 官方 API 上传 CSV 并读取状态。API 凭证仅保留在自己的电脑上，不加入代码、日志、论文或提交包。最终成功提交必须有 COMPLETE 状态和平台返回的分数，上传成功本身不代表评分完成。')
heading('材料与运行结束')
para('复现最新论文使用 report/main_v2.tex，展示使用 presentation_v2.pptx。旧版报告和压缩包保留用于追溯。运行结束先把模型、日志和预测下载到本地并校验，再关闭云服务器；关机状态须以云平台为准。姓名、学号与实际分工由组员填写。')
c.showPage()

''' + text[end:]
(root/'docs/build_user_guide_v2.py').write_text(text,encoding='utf-8')

flow=(root/'docs/build_chinese_flow.py').read_text(encoding='utf-8')
flow=flow.replace("'独立验证','逐类 Dice、mIoU、边界 F1'","'独立验证','干净／扰动 Dice 与完整验证'")
flow=flow.replace("'从零训练','仅训练集参与梯度更新'","'从零训练与增强','结构对照后继续外观训练'")
flow=flow.replace("'选择并冻结模型','按验证 macro Dice 选检查点'","'选择并冻结模型','源验证决定检查点与变体'")
flow=flow.replace("'生成提交 CSV','RLE 编码与逐像素回解'","'生成提交 CSV','C-order 编码、空格与回解'")
flow=flow.replace("'原尺寸推理','重叠滑窗平均概率'","'原尺寸推理','滑窗与源验证选定的 D4'")
flow=flow.replace("'整理提交材料','代码、权重、日志、论文'","'官方评分与交付','API 评分、备份、关机'")
flow=flow.replace('四组对照：基线、上下文、边界监督、组合模型。每组保存配置、逐轮指标和最佳／最新检查点。','四组结构对照 + 两组外观鲁棒性训练。编码诊断单独记录，Kaggle 分数不参与检查点排序。')
flow=flow.replace("f'项目流程图.{ext}'","f'项目流程图_v2.{ext}'")
(root/'docs/build_chinese_flow_v2.py').write_text(flow,encoding='utf-8')
print('Prepared updated guide and flowchart builders')
