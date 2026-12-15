# 航拍图像地表覆盖分割 · 最终版

Kaggle 后补提交 59873820 已完成，Public 0.60643，Private 0.60868。采用 edges_v6.csv，SHA-256 为 13b1377ec3c9bb776608e7dfa6d65db3f91cb9a29ddfbc3017ed88d4e12b3120。上一轮 hydro_v5.csv 的 Private 略高，为 0.60903，Public 为 0.58970。完整回执见 analysis/improvement_v6/api_latest.json。各轮文件与哈希见 analysis/final_verified.json。

## 如何复现

在克隆的仓库根目录运行命令。按 README.md 从 Release 下载需要的检查点，用 restore_checkpoint.py 核验并恢复。环境、Hugging Face 下载、原始训练和训练日志详见 TRAINING.md。推理环境为 Ubuntu 22.04、Python 3.12、torch 2.6.0+cu124、scipy 1.15.1 和单张 RTX 4090。安装 PyTorch 后再安装 requirements-reproduce.txt。训练使用指定课程训练集从零初始化，先比较四个 U-Net 变体，再从自己的 combined 第 39 轮继续外观增强训练 12 轮。最终采用 runs/v2_robust_aug/best.pt。无需下载任何外部模型。

**直接复现最终推理**只需仓库代码、v2_robust_aug-best.pt 和在比赛页面获得的原始压缩包。以下命令在项目根目录运行，把 competition.zip 替换为原始包路径。06 保存原始预测证据，请将它解压到另一目录，以免输出目录已存在。

```bash
python extract_competition.py competition.zip --split test
python predict_v6.py --images official_evaluation/inputs --chunk 4
python -m pytest -q tests
```

predict_v6.py 校验权重、验证记录、946 个文件名和 SHA-256。D4 的八种旋转翻转在两个尺度上分别平均，滑窗大小 512，重叠 128。预测用自动混合精度，概率累加为 FP32。四类依次为其他、建筑、水体、树木。CSV 按行展开、从 1 开始计数，空类为一个空格。每个像素恰归一类。输出位于 official_runs/edges_v6，含 PNG、提交文件、推理计划及审计结果。脚本不会自动上传。不同硬件、库版本或批次可能使临界像素不同，随附 CSV 是实际计分文件。

## 验证推理规则

下面的命令仅用于重新开展实验。请在新副本运行，避免覆盖封存记录。VAL 文件不进入训练。验证阶段使用单独的 100 张图，与官方测试图像文件名和 SHA-256 均无重合。屋顶多边形与树冠抽样点由 Codex 目视近似标记，位置和标签保存在 analysis/improvement_v3 和 improvement_v4，可逐例复查。原图没有官方标注，后续实验重复参考了部分验证结果。水体实验使用带程序生成水面的源域验证图，模拟图不能替代真实水体标注。

```bash
python extract_competition.py competition.zip --split val
python v3_views.py --views aug_512_rgb aug_320_rgb mix_512_rgb aug_704_rgb aug_512_gray
python score_val_roofs.py
python choose_roof_gate.py
python choose_roof_gate.py --confirm
python v4_point_sheets.py
python choose_canopy.py
python choose_canopy.py --check
python v5_water_probe.py
python choose_hydro.py
python choose_hydro.py --check
python choose_outline.py
python choose_outline.py --check
python channel_probe.py
python channel_probe.py --check
```

水体实验依赖按 TRAINING.md 准备好的 data/syntheworld/val 与 manifests/validation.csv。channel_probe.py 在 v5_water_probe.py 后运行。V3、V4、V5 可分别用 predict_v3.py、predict_v4.py、predict_v5.py 复现，原始 chunk 依次为 2、4、4。V6 将屋顶和树影边缘处理、窄水面判断合并评测，无法从总分拆分各自贡献。前一轮成绩促使我们进一步验证，未用测试图训练、生成伪标签或拟合统计量。

## 论文与核查

论文源文件为 report/main_final.tex。填写作者、学号和实际分工后在 report 目录运行 tectonic main_final.tex。正文 7 页，参考文献另占 1 页。论文第 5 页表 5 为官方结果。旧版说明、配置与脚本中的旧分数记录的是当时的实验阶段。

若要核验已有文件，在独立克隆中恢复 v2_robust_aug-best.pt，将 06_official_evaluation.zip 中的 ground_cover_project/official_runs 合并到根目录的 official_runs，再运行 python collect_final.py 6。此命令对齐各轮官方编号、文件名、字节数、CSV 哈希、审计和代码哈希。06 中的 *.validation.json 记录编码时尚未上传的状态，实际提交以 API 回执为准。

- [课程训练数据](https://huggingface.co/datasets/emiliiia/SyntheWorld-Ground-Cover-4Class)
- [比赛与官方测试数据](https://www.kaggle.com/competitions/ground-cover-segmentation-challenge-by-duality-ai-lunate-ai/overview)
- [比赛提交列表](https://www.kaggle.com/competitions/ground-cover-segmentation-challenge-by-duality-ai-lunate-ai/submissions)
