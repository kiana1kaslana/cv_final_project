# 航拍图像地表覆盖分割

小组期末项目。用从零训练的 U-Net 将航拍图像逐像素划分为其他、建筑、水体和树木。课程训练集为 [SyntheWorld 四类数据](https://huggingface.co/datasets/emiliiia/SyntheWorld-Ground-Cover-4Class)，训练 24,080 张，源域验证 6,020 张。

[论文 PDF](report/main_final.pdf) · [论文源码](report/main_final.tex) · [项目流程图](docs/figures/项目流程图_final.png) · [答辩材料](docs/presentation) · [训练日志](experiments/runs) · [检查点与评测附件](https://github.com/kiana1kaslana/cv_final_project/releases/tag/v1.0.0)

## 官方结果

[Kaggle 比赛](https://www.kaggle.com/competitions/ground-cover-segmentation-challenge-by-duality-ai-lunate-ai/overview)的后补提交共覆盖 946 张测试图、3,784 行记录。主版本是第 6 版，同一次提交的两项成绩都超过了 0.60。第 5 版的私榜略高。每次提交都保留了[编号与文件哈希](analysis/final_verified.json)以及[官方 API 回执](analysis/improvement_v6/api_latest.json)。

| 推理方案 | Public Dice | Private Dice |
| --- | ---: | ---: |
| 旋转和翻转平均 | 0.51390 | 0.53034 |
| 加入双尺度屋顶筛选 | 0.54830 | 0.58242 |
| 加入树冠判断 | 0.56675 | 0.59927 |
| 加入大水面判断 | 0.58970 | **0.60903** |
| **边缘与窄水面处理 · 59873820** | **0.60643** | 0.60868 |

![按提交顺序对比公榜和私榜成绩](docs/figures/official_progress.png)

后四轮使用同一份外观增强训练权重。独立 VAL 目录只用于验证推理规则，其中屋顶和树冠为目视近似标注。水体压力测试用源域验证图模拟水面。测试图未参与训练。论文说明了前期比赛反馈、验证限制和各轮实验顺序。

## 组员如何同步

```bash
git clone https://github.com/kiana1kaslana/cv_final_project.git
cd cv_final_project
git pull --ff-only
```

各自新建分支修改，通过 Pull Request 合并。只编辑论文或答辩材料时无需下载模型。论文入口为 [report/main_final.tex](report/main_final.tex)，小组姓名、学号和实际分工尚待填写。修改论文后进入 `report` 目录运行 `tectonic main_final.tex`。阶段 PPTX 讲到 D4，第 11 页配合最新成绩图和更新的提词使用。

## 运行与核验

使用 Python 3.12 和 CUDA 环境，在仓库根目录运行。完整训练方法见 [TRAINING.md](TRAINING.md)，其中较早版本的分数仅作实验记录。推理和验证规则见 [FINAL.md](FINAL.md)。

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements-reproduce.txt
python -m pytest -q tests
```

**只复现最终预测**时，从 [Release](https://github.com/kiana1kaslana/cv_final_project/releases/tag/v1.0.0) 下载 `v2_robust_aug-best.pt` 放到 `runs/v2_robust_aug/best.pt`。也可以使用已经登录且有仓库读权限的 GitHub CLI 下载。此命令适用于首次下载，已有文件请先核对哈希。

```bash
gh release download v1.0.0 -p v2_robust_aug-best.pt -O v2_robust_aug-best.pt
python restore_checkpoint.py v2_robust_aug-best.pt
```

通过自己的 Kaggle 账号下载比赛数据，按实际路径替换 `competition.zip`。

```bash
python extract_competition.py competition.zip --split test
python predict_v6.py --images official_evaluation/inputs --chunk 4
```

输出文件位于 `official_runs/edges_v6/edges_v6.csv`。推理会核对输入与模型哈希，再逐图验证 RLE。该命令不上传 Kaggle。

## 数据与附件

- [experiments](experiments) 保存训练配置、每轮指标、曲线数据和划分清单。完整日志和诊断图见 Release 的 `03_training_logs.zip`。
- [release.json](release.json) 记录 12 份检查点和两个压缩包的路径、大小与 SHA-256。其他权重同样可以用 `python restore_checkpoint.py 下载的文件名.pt` 恢复。下载附件不需要改动仓库中的源代码。
- `06_official_evaluation.zip` 包含新增四轮预测、CSV、冻结方案和审计记录。请解压到独立目录，避免和新的推理结果冲突。两个 ZIP 内部均以 `ground_cover_project/` 为根目录。
- 请勿提交原始数据、账号凭证、服务器登录信息或大模型文件。数据使用遵守课程与比赛规则。
