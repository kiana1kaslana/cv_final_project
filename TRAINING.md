# 航拍图像地表覆盖分割课程项目

本项目遵守用户提供的课程要求：**禁止预训练模型；测试集不参与训练或任何训练决策。**
模型完全随机初始化，本代码不下载或加载预训练底模。

## 任务与交付

- 其他=0、建筑=1、水体=2、树木=3；255 忽略。
- 小组展示 10 分钟，第 15–16 周；具体时段以群通知为准。
- 1 月 5 日第 18 周提交到 eLearning：代码与 checkpoint（可用外链）、训练日志、课程论文 PDF。
- 论文使用 CVPR2027 双栏模板，正文不超过 8 页，参考文献不计入。
- 已完成四组全量实验，每组40轮，使用24,080张训练图和6,020张验证图。正式结果以 `analysis/full_results.json` 和各组独立评测记录为准。
- 已取得 946 张官方测试图并完成官方评测。短程 `pilot_` 记录用于检查流程，结构对照结论来自 `full_` 实验。

## 2026-12-11 后续评测与改进

相同的第39轮预测采用比赛文字说明的 F-order 编码时，Public/Private Dice 为 **0.24786 / 0.24979**；改用下载示例代码的 C-order 编码后，为 **0.42751 / 0.43810**。这是同一批掩码的编码诊断，不能算作训练提升。完整记录在 `analysis/improvement_v2/encoding_diagnostic_result.json`。

后续训练从本项目自己的随机初始化训练结果继续，不使用外部预训练权重。两组各12轮：较强的外观增强，以及同样增强加 MixStyle。训练只读取原24,080张训练图，按固定384张源验证图的干净／扰动表现选择检查点，再复评全部6,020张验证图。后续实验开始于首次官方评测之后，须在论文中披露这一顺序。

新训练和官方结果以 `runs/robust_study_v2/status.json`、`selection.json` 及 `analysis/improvement_v2/official_robust_result.json` 为准；文件尚未产生时，不能把训练计划表述为已完成结果。`main_v2.tex` 和 `presentation_v2.pptx` 是新一版论文／展示入口，旧版材料保留用于追溯。

最终编码使用新入口并显式指定顺序：

```bash
python submission_reference.py --predictions predictions --output submission.csv --order C
```

`submission.py` 保留原始 F-order 实现，仅用于复现第一次诊断。它与比赛下载示例存在顺序差异，不是最终提交推荐入口。新入口对空类别写入一个 ASCII 空格，避免 CSV 被判定为空值。

## 已完成的正式结果

以下均为完整合成验证集上的实测值，单位为百分比。每组从随机初始化训练40轮，按未舍入的验证macro Dice选择检查点。

| 模型 | macro Dice | mIoU | 边界 F1 | 参数量 |
|---|---:|---:|---:|---:|
| 基线 | 97.07 | 94.35 | 95.56 | 7.85M |
| 上下文 | 97.09 | 94.40 | 95.52 | 10.47M |
| 边界监督 | 97.14 | 94.49 | 95.98 | 7.85M |
| 组合模型 | 97.15 | 94.50 | 95.94 | 10.47M |

初始结构对照选择组合模型第39轮检查点。它比基线高0.080个百分点，比边界组高0.008个百分点；边界组参数更少且边界F1更高。单种子实验不能证明稳定排序，官方结果和后续增强实验单独列出。每组原始结果、逐图诊断、条件性配对bootstrap区间和训练配置均随包提供。

`selected_model.pt` 是精简推理权重，与选中完整检查点逐张量一致。解压代码包后，可在项目根目录使用：

```bash
python predict.py --checkpoint /path/to/selected_model.pt --input /path/to/images --output predictions
python submission_reference.py --predictions predictions --output submission.csv --order C
```

这两条命令也可处理自备演示图片；演示输出不能当作官方测试成绩。继续训练使用检查点包中的完整 `best.pt` 或 `last.pt`。

## 方法与公平对照

从零实现 U-Net（同分辨率卷积、GroupNorm、双线性上采样），并测试两个模块：

1. 瓶颈处并行空洞卷积（膨胀率 1/2/4/8），融合多尺度上下文。
2. 从训练标注提取四邻域类别边界，通过辅助边界头和二元交叉熵监督解码器。

四组配置：`baseline`、`context`、`boundary`、`combined`。它们使用相同划分、增强、优化器、损失主体和训练轮数。
主损失为 0.5 CE + 0.5 soft Dice；边界组额外使用 0.2 倍边界损失。
这是对已有技术的组合与课程实验研究，不宣称发明 U-Net、空洞卷积或边界监督。
模块提升必须由实验支持；不保证组合模型一定优于基线。

## 环境

Linux + Python 3.10–3.12 + PyTorch 2.5 或更高（服务器实际使用 Python 3.12.8、PyTorch 2.6.0+cu124）。先根据 NVIDIA 驱动安装兼容的 CUDA 版 PyTorch：
https://pytorch.org/get-started/locally/

```bash
python -m venv .venv
source .venv/bin/activate
# 安装匹配驱动的 CUDA PyTorch 后：
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

所有命令在本项目根目录运行。服务器现有环境若已满足依赖，可直接使用其 Python；避免修改其他项目环境。

为复现本次实验，`requirements-reproduce.txt` 固定了实际使用的核心依赖版本；完整软件记录保存在每组的 `pip_freeze.txt`。
在 Python 3.12 的新环境中，可按以下顺序安装。CUDA 12.4 的安装索引来自 [PyTorch 官方历史版本说明](https://docs.pytorch.org/get-started/previous-versions/)：

```bash
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements-reproduce.txt
```

这些版本来自实际服务器环境记录；不同操作系统、驱动或硬件下不保证逐位相同的浮点结果。

## 数据下载与审计

只从老师指定数据仓库下载，固定 revision，SHA256 校验 ZIP，安全解压。

```bash
python prepare_data.py --root data/syntheworld --train-shards 1 --val-shards 1 --discard-zips
python audit_data.py --root data/syntheworld
```

第一步约下载 1GB，可用空间应大于 3GB。正式全量取 24 个训练分卷和 6 个验证分卷：

```bash
python prepare_data.py --root /path/with/enough/space/syntheworld --train-shards 24 --val-shards 6 --discard-zips
python audit_data.py --root /path/with/enough/space/syntheworld
```

`/path/with/enough/space` 是需替换的路径。程序每个分卷解压后可删除其 ZIP，减小峰值空间。
正式下载前检查剩余空间；下载脚本会保留至少约 1GiB 的安全余量。
`pairs.csv` 是完整官方清单；`manifests/` 仅列出已下载的样本。扩大数据集后必须重新审计。
审计拒绝跨 train/validation 的解码 RGB 完全重复；该检查不能证明相近场景完全独立，应另外检查来源元数据和相似图。
数据许可 CC BY-NC 4.0，报告引用原始数据作者和课程重映射版本。

## 小规模验证与正式训练

以下是快速验证命令，不能把这些成绩写成最终全量结果：

```bash
python train.py --config configs/baseline.yaml --output runs/pilot_baseline --epochs 5 --size 256 --width 16 --max-train 512 --max-val 128 --workers 2
python evaluate.py --checkpoint runs/pilot_baseline/best.pt --output runs/pilot_baseline/evaluation --max-val 128
python plot_logs.py runs/pilot_baseline
```

正式实验不加缩小规模的参数：

提交包中的 `runs/full_*` 已保存完整结果。重新从零训练时，请使用新的输出目录，例如 `runs/repro_baseline`；也可在仅解压代码的新工作目录运行以下命令。现有检查点可直接用于后面的复评与预测。

```bash
python train.py --config configs/baseline.yaml --output runs/full_baseline --workers 6
python train.py --config configs/context.yaml --output runs/full_context --workers 6
python train.py --config configs/boundary.yaml --output runs/full_boundary --workers 6
python train.py --config configs/combined.yaml --output runs/full_combined --workers 6
```

默认 512×512，宽度 32，batch=4，40 epochs，AdamW，lr=3e-4，warmup+cosine。正式实验使用 6 个数据加载进程，上述命令显式覆盖配置文件中的默认值。
正式跑前测量一轮耗时；这些是实验起始设置，并非最优参数声明。
预算允许时对基线与最佳方案用 3 个种子复核，汇报均值和标准差。
训练进程建议放在 tmux；不要并发启动多组占满显存。

恢复必须使用原配置、原数据清单、原输出目录：

```bash
python train.py --config configs/baseline.yaml --output runs/full_baseline --workers 6 --resume runs/full_baseline/last.pt
```

若原先使用了命令行覆盖参数，恢复时也要提供相同参数。checkpoint 含模型、优化器、调度器、AMP 和随机状态。
只加载自己生成的可信 checkpoint；PyTorch 完整训练状态采用 pickle 序列化。

## 评测与日志

```bash
python evaluate.py --checkpoint runs/full_baseline/best.pt --output runs/full_baseline/evaluation
python plot_logs.py runs/full_baseline
```

全局累计 4×4 混淆矩阵（行是真值、列是预测）；计算逐类 IoU/Dice、mIoU、macro Dice、像素准确率。
真值255完全忽略；预测和真值均不存在的类别不参与宏平均，返回 null；有误报而无真值的类别记0。
以验证 macro Dice 选最佳 checkpoint。本地分数是合成验证集成绩，不是 Kaggle 官方分数。
所有验证不做随机增强、不更新模型；训练指标受增强影响，不能直接当作原图训练集推理指标。

每组输出：`config.json`、`environment.json`（硬件、版本、样本数、源码哈希）、`pip_freeze.txt`、
`data_audit.json`、`epochs.jsonl`（每轮详细训练/验证指标及损失分量）、`metrics.csv`、`best.pt`、`last.pt`、`status.json`。
图像例子固定取前几项以便复查，不根据视觉效果筛选。正式报告另外分析典型失败场景。

## 新图预测

```bash
python predict.py --checkpoint runs/full_baseline/best.pt --input /path/to/images --output predictions
```

重叠滑窗平均概率并恢复原图尺寸，输出类别ID PNG和彩色PNG。可加 `--flip` 测试水平翻转融合。
官方 CSV 格式为 `id,class,predicted`，每张图四行。最终按下载示例代码的 C-order 逐行展开，位置从1开始，空类别写一个 ASCII 空格。比赛文字说明中的 F-order 冲突和实际诊断记录见前文。
运行 `python submission_reference.py --predictions predictions --output submission.csv --order C` 生成文件并检查逐像素编码回解一致性。正式946图推理还通过 `audit_official_predictions.py` 核对全部行ID、原始尺寸与固定输入哈希。
官方测试下载和提交需要平台账号授权，已取得的真实评分以 API 记录为准。
测试集只交给 `predict.py`；不做伪标签训练，不据其分布统计调整训练，不人工标注测试数据。

## 测试与图示

```bash
python -m pytest -q
python make_diagrams.py
```

`docs/figures/` 提供流程图与模型图的 PNG、SVG、PDF；`docs/workflow.mmd` 为中文 Mermaid 源文件。
`report/` 保存 CVPR2027 论文源文件和官方样式。更新版分析初始四组结构实验和后续鲁棒性实验，明确单种子、划分相关性、顺序评测与编码冲突的限制。姓名、学号及实际分工待组员填写。

## 来源

- 课程数据：https://huggingface.co/datasets/emiliiia/SyntheWorld-Ground-Cover-4Class
- 比赛：https://www.kaggle.com/competitions/ground-cover-segmentation-challenge-by-duality-ai-lunate-ai/overview
- U-Net：https://arxiv.org/abs/1505.04597
- DeepLab 多尺度上下文：https://arxiv.org/abs/1606.00915
- CVPR2027 官方模板：https://github.com/cvpr-org/author-kit/releases/tag/CVPR2027-v1

提交包不包含服务器密码、Kaggle令牌或其他凭据。大型数据不打包，提供下载脚本与版本记录。

## 20GB数据盘的全量存储方案

解压后的全量数据超过20GB，因此服务器保留原始ZIP（约15.8GB），由 PairStore 按需解码，兼容同样的数据清单。
以下命令自动取得固定版本的元数据，再以最多四个连接断点续传全部分卷，不解压，并保留2GiB余量：

```bash
python stage_parallel_data.py --root /data/ground_cover/syntheworld --workers 4
python run_full_experiments.py --data-root /data/ground_cover/syntheworld --epochs 40 --batch-size 4 --workers 6
```

也可给第二条命令加 `--download --download-workers 4`，自动执行下载。官方校验清单哈希硬编码，镜像只用于传输，文件必须与官方校验值一致。
`stage_server_data.py --root /data/ground_cover/syntheworld --archive-only --train-shards 24 --val-shards 6` 是串行下载替代方案。
`run_full_experiments.py` 可顺序运行全量审计、四组实验、评测与曲线导出，状态写入 `runs/full_study_status.json`。

## 完整实验后的分析与材料重建

```bash
python postprocess_full_study.py --data-root /data/ground_cover/syntheworld
python report/write_full_results.py
```

分析脚本要求四组正式实验均完成且协议一致，才生成结果表和选模记录。错误案例包含固定首张图、最低逐图 Dice、最低像素准确率以及有足够水体标注时的最低水体 Dice；这些诊断样本不能替代全局指标。
四组检查点还会分别保存逐图混淆矩阵，再对同一组验证图像进行 2,000 次配对重采样，重新累计全局混淆矩阵并计算 Dice 差值的 95% 百分位区间。
`analysis/paired_bootstrap.json` 记录结果、固定种子和检查点哈希。这些区间只描述固定检查点下的图像采样波动，不覆盖训练种子、检查点选择、相近场景相关性或跨域泛化的不确定性。
配对重采样与百分位区间定义参见 [SciPy 方法说明](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html)；实现仅依赖 NumPy。
`report/write_full_results.py` 根据完整记录生成摘要、结果表、定量分析和结论，并由 `report/main.tex` 引入。定性讨论保存在 `report/full_qualitative_discussion.tex`，对应的图像检查记录为 `analysis/qualitative_observations.json`。

初始论文在 `report/` 目录运行 `tectonic main.tex --keep-logs` 编译。更新版先运行 `python report/write_robust_results.py`，再在 `report/` 目录编译 `tectonic main_v2.tex --keep-logs`。中文版指南的生成器需要 ReportLab 和 Windows 微软雅黑字体；已生成的 PDF 可以直接使用。
展示为可编辑 PPTX。其生成脚本使用 Codex 附带的 ArtifactTool 运行时；训练与评测不依赖该运行时。

`export_checkpoint.py` 可从完整检查点导出较小的推理文件，逐张量核对权重没有改变。推理文件不能用来恢复优化器；续训仍使用 `last.pt`。
`package_submission.py` 用于初始版本。`package_v2.py` 额外要求两组续训完成、官方评分返回、输入／编码审计通过且远程备份已核验，才创建更新版提交包。两者都拒绝覆盖已有发布目录。

## 官方测试数据的账号步骤

当前已完成账号授权、规则接受、官方数据下载与评分。复现者须使用自己的 Kaggle 账号和凭证，凭证不得加入提交包。操作和编码注意事项见更新版《项目说明与复现指南》第5页。
当前官方 CLI 支持 `kaggle auth login`；认证方式见 [Kaggle 官方文档](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md)。
授权后，可用 `kaggle competitions files` 查看文件，再用 `kaggle competitions download` 下载至独立目录，具体参数见 [比赛命令文档](https://github.com/Kaggle/kaggle-cli/blob/main/docs/competitions.md)。
测试数据不加入本项目训练、验证清单。本次通过 Late Submission 获得真实成绩，后续开放状态仍以平台和课程说明为准。

## 固定 D4 推理对照

`analysis/improvement_v2/tta_plan.json` 在对照开始前固定唯一候选：四种直角旋转及其水平反射，共8个视角。逆变换后平均类别概率；没有尺度、类别阈值或权重搜索。相同384张源验证图上的选模分数从0.96226175提升到0.96510605，选用D4。模型权重仍为外观增强第12轮。

```bash
python predict_d4.py --checkpoint runs/v2_robust_aug/best.pt \
  --input /path/to/official/test --output predictions_d4 --tile 512 --overlap 128
python submission_reference.py --predictions predictions_d4 --output submission_d4.csv --order C
```

`runs/tta_study_v2/result.json` 保存完整配对验证结果，`analysis/improvement_v2/official_d4_result.json` 保存独立官方成绩：Public **0.51390**、Private **0.53034**（提交59713235，COMPLETE）。同一检查点不加D4时为0.46405/0.49317。该实验是在观察到增强模型官方成绩后开展的后续研究；源验证决定是否采用候选，不能将整个迭代过程描述成首次接触测试集的一次性评测。
