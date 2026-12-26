# CIFAR-10 训练标签噪声与损失函数比较

在相同网络、划分和训练预算下，比较交叉熵（CE）、标签平滑、广义交叉熵（GCE）与对称交叉熵（SCE）。主实验采用 0%、20%、40% 对称噪声，另有 20%、40% 非对称噪声对照。每组使用种子 0、1、2，分别训练 80 轮，共 36 + 24 = 60 次。训练集、验证集和测试集各有 45,000、5,000 和 10,000 张图像。

## 1. 直接查看与只读核验

本仓库提供实验代码、配置、划分索引、噪声标签、训练日志、测试结果和图表。含个人信息的报告和演示视频单独提交。查看下表或核验记录无需下载原始图像或模型权重。

| 材料 | 位置 |
|---|---|
| 主实验逐种子结果与汇总 | [逐种子 CSV](results/main/summary_by_seed.csv) · [均值与标准差](results/main/summary_mean_std.csv) |
| 非对称对照 | [逐种子 CSV](results/followup/summary_by_seed.csv) · [均值与标准差](results/followup/summary_mean_std.csv) · [类别召回率](results/followup/involved_class_recall.csv) |
| 单次训练示例 | [逐轮日志](results/main/ce_symmetric_0.40_seed0/history.csv) · [测试指标](results/main/ce_symmetric_0.40_seed0/test_metrics.json) |
| 主要图表 | [准确率](figures/test_accuracy_vs_noise.png) · [Macro-F1](figures/test_macro_f1_vs_noise.png) · [学习曲线](figures/learning_curves_symmetric_40.png) |
| 报告矢量图 | [准确率](figures/test_accuracy_vs_noise.pdf) · [Macro-F1](figures/test_macro_f1_vs_noise.pdf) · [CE 与标签平滑](figures/report/curves_ce_ls.pdf) · [GCE 与 SCE](figures/report/curves_gce_sce.pdf) |
| 失败分析 | [误分类样本](figures/failure_examples.png) · [类别召回率图](figures/per_class_recall.png) · [召回明细](results/failure/per_class_recall.csv) · [主要混淆](results/failure/top_confusions.csv) |
| 复现设置 | [配置](configs/experiment.yaml) · [划分](data/splits/split_meta.json) · [实际错标数](data/noise/noise_meta.json) |

以下命令均在项目根目录执行。只读核验仅使用 Python 3.10 或更高版本的标准库。

```bash
python scripts/verify_results.py
```

在 Windows PowerShell 中可运行 `py -3 .\scripts\verify_results.py`。追加 `--demo` 可在核验通过后查看 40% 对称噪声、CE、种子 0 的第 26 轮和第 80 轮训练与验证准确率。

该命令逐项检查训练轮次、最佳与末轮检查点的元数据、每次测试结果及两套汇总表，并输出训练失败次数、配对差值和同等实际错标量下的对照。它不重新推理。不同 Python 版本计算标准差可能有浮点末位差异，核验使用 1e-12 的绝对误差阈值。非对称汇总表有 36 行逐种子记录，其中 12 行复用主实验的干净对照。不要重复计数。

所有主要均值和样本标准差都包含三个种子。主实验有三次从第一轮起接近随机猜测。对称噪声 40% 时，GCE 减 CE 的准确率差为 29.60 个百分点，双方均未失败的种子 0、2 上为 6.57 个百分点。后一项仅为敏感性分析。非对称噪声只改五个源类别，名义 20% 和 40% 对应实际 10% 和 20%。同样改动 9000 个标签时，GCE 的非对称准确率比对称准确率低 9.24 个百分点。

## 2. 从归档记录重新汇总和绘图

推荐使用 Python 3.10–3.12 的独立环境。以下为 Linux / macOS 示例。Windows PowerShell 可用 `.venv\Scripts\Activate.ps1` 激活环境。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install "PyYAML==6.0.3" "numpy==1.26.4" "matplotlib>=3.9.1,<3.10" "pillow==11.1.0"
python scripts/summarize_main.py
python scripts/summarize_followup.py
python scripts/plot_main.py
python scripts/verify_results.py
```

前两个脚本使用日志及测试 JSON，覆盖对应目录的两张汇总 CSV。绘图脚本从主实验 CSV 重建准确率、Macro-F1 及学习曲线。以上步骤无需 PyTorch、GPU、权重和原始图像。只需看图时直接打开已有 PNG。脚本会寻找系统中的中文字体，如 Noto Sans CJK、微软雅黑或苹方。若找不到，可将环境变量 `CJK_FONT` 设为本机中文字体文件的完整路径。

绘图脚本同时输出矢量 PDF 和 360 dpi 的 PNG。报告第 6 页按方法分为两组，每组的三列依次展示含噪标签训练准确率、原始标签训练准确率和干净验证准确率。颜色和线型区分三个训练种子。

类别召回与混淆统计需要逐样本预测，无法仅从总体准确率恢复。归档已包含这些结果。需要重新生成时执行下一节的训练与推理。误分类脚本还会生成[报告用样本图](figures/report/failure_examples.pdf)，保留每张原图的 32 × 32 像素，并将预测标签作为文字嵌入。

## 3. 在独立目录从头复现

### 环境与数据

原始正式训练使用 Python 3.10.22、PyTorch 2.14.0+cu132、torchvision 0.29.0+cu132 和单张 RTX 4090，主实验每轮约 6.2 秒。下例使用同一 CUDA 构建。其他硬件应先选择与驱动匹配的 [PyTorch 构建](https://pytorch.org/get-started/locally/)，再安装 [项目依赖](requirements.txt)。纯 CPU 可将第一条命令末尾的 `cu132` 换成 `cpu`，耗时会增加。

```bash
python -m pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu132
python -m pip install -r requirements.txt
python scripts/check_env.py
python scripts/check_model.py
python scripts/check_losses.py
python scripts/make_split.py
python scripts/make_noise.py
python scripts/check_datasets.py
```

数据来自 [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)（Krizhevsky, 2009, *Learning Multiple Layers of Features from Tiny Images*）。首次调用划分脚本会尝试从镜像下载并解压，压缩包 MD5 为 `c58f30108f718f92721af3b95e74349a`。若镜像不可用，可从官网获取 Python 版压缩包，保存为 `data/cifar10/cifar-10-python.tar.gz` 再运行。下载与划分可能写入数据目录。已附的索引、标签可复用，噪声脚本会逐项核对标签并写入元数据。划分、噪声种子均为 2026。

### 训练与评估

训练脚本要求显式指定独立实验名。下例写入 `runs/repro01/results/` 和 `runs/repro01/figures/`，保留根目录的归档。单次试运行可先用 `--limit 1` 执行一组 80 轮训练，再用相同名称继续。不要并发操作同一实验名。

```bash
python scripts/run_main_batch.py --run repro01 --limit 36
python scripts/run_followup_batch.py --run repro01 --limit 24
python scripts/summarize_main.py --run repro01
python scripts/summarize_followup.py --run repro01 --recall
python scripts/plot_main.py --run repro01
python scripts/failure_cases.py --run repro01
python scripts/verify_results.py --results runs/repro01/results
```

默认请求 CUDA，没有可用显卡时停止。CPU 实验应在两个训练命令、带 `--recall` 的汇总命令及误分类命令后都加 `--device cpu`，并使用新的实验名。批处理会跳过同时具备完整日志、两个权重、检查点元数据和测试指标的组合。训练已完成但缺少测试指标时仅补评估。训练中断时保留未完成目录并按原种子重新训练。更换硬件或配置时请使用另一个实验名。

训练阶段只用训练标签更新参数。验证准确率最高的检查点优先，并列时按验证损失升序、轮次升序选择。训练结束后在主检查点和末轮评估 Accuracy 与 Macro-F1。类别分析另行载入主检查点，不反馈到选模。原训练结果由 CUDA 生成。跨设备推理或重训可能有差异。CPU 抽查对称噪声 40%、种子 0 的 CE 与 GCE，准确率相对原记录分别为 −0.01 和 +0.02 个百分点，未替换原指标。

## 4. 文件与报告

- `src/` 包含数据划分、标签噪声、网络、损失、指标和训练实现。`scripts/` 提供上面的命令入口。
- 原始 CIFAR-10、模型权重、本地环境和含姓名学号的报告均在 .gitignore 中排除。若只获取代码和轻量记录，可按第 3 节重新获取数据和训练权重。
- 已完成正式训练前的 60 轮预算检查，见 [检查记录](results/capacity/ce_symmetric_0.40_seed0/history.csv)。第 50 至 60 轮的含噪标签准确率上升 3.43 个百分点，触发统一改为 80 轮。预算检查和试跑不参加正式统计，复现正式实验时无需重复。
- 报告排版文件仅在本地保留。若另有 `报告.tex`，可在项目根目录运行 `tectonic 报告.tex`。编译优先使用本地 `.report-fonts/` 中的字体，缺少该目录时需安装 Times New Roman、Noto Serif CJK SC 和 Noto Sans CJK SC。运行实验和核验结果不需要 LaTeX。
- 本项目为个人课程实验。Cursor 中的 Grok 辅助代码、批量训练、图表和文字整理，OpenAI Codex 辅助核验结果、补充分析、完善复现脚本与报告排版。
