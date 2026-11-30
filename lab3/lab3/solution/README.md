# 实验三：CIFAR-10 图像分类（PyTorch）

当代人工智能课程作业三 —— 图像分类模型的设计与实现

---

## 目录结构

```
solution/
├── dataset.py           # 数据集下载、45000/5000 划分、两档数据增强、DataLoader
├── models.py            # SimpleCNN / CIFAR版ResNet18 / ResNet18+SE / 预训练微调
├── train.py             # 训练引擎：训练循环、验证评估、LR调度、早停、日志
├── evaluate.py          # 混淆矩阵、每类准确率、分类报告、误分类样本收集
├── visualize.py         # 学习曲线、混淆矩阵热力图、误分类样本、Grad-CAM、特征图
├── main.py              # 主入口：训练 + 评估 + 生成全部图表
├── experiments.py       # 对照/消融实验一键脚本（14 组，报告数据来源）
├── eval_checkpoint.py   # 断点补评：加载已有权重重跑评估与全部可视化
├── status.py            # 训练进度实时查看器
├── download_cifar.py    # 多源断点续传下载工具（网络慢时用）
├── prepare_data.py      # 一次性数据准备与校验脚本
├── smoke_test.py        # 全链路自检（22 项检查，不需下载数据集）
├── requirements.txt
├── 实验报告.md           # 完整实验报告
└── README.md
```

运行产物统一写入 `runs/<实验名>/`：

| 文件 | 内容 |
|---|---|
| `best_model.pth` | 验证集准确率最优的模型权重 |
| `history.json` | 训练配置 + 每 epoch 的 loss/acc/lr 记录 |
| `summary.json` | 训练配置 + 测试集总体/每类指标 |
| `test_predictions.npz` | 测试集逐样本预测，用于复现混淆矩阵 |
| `test_metrics.json` | 总体指标 + 每类 precision/recall/f1 |
| `test_report.txt` | sklearn 风格分类报告 |
| `test_confusion_matrix.txt` | 混淆矩阵原始数值 |
| `curves.png` | loss / accuracy 学习曲线 |
| `lr_schedule.png` | 学习率变化曲线 |
| `confusion_matrix.png` | 混淆矩阵热力图 |
| `confusion_matrix_normalized.png` | 按行归一化的混淆矩阵 |
| `per_class_accuracy.png` | 每类准确率与 F1 柱状图 |
| `misclassified_samples.png` | 误分类样本网格图 |
| `grad_cam.png` | Grad-CAM 热力图叠加 |
| `feature_maps.png` | 卷积层特征图可视化 |

---

## 环境

已在 Python 3.14.0 + Windows 11 环境实测通过。

### 推荐配置（GPU）

| 组件 | 版本 |
|---|---|
| 显卡 | NVIDIA GeForce RTX 4070 Laptop (8.6 GB) |
| PyTorch | 2.6.0+cu124 |
| torchvision | 0.21.0+cu124 |
| numpy | 2.5.4 |
| scikit-learn | 1.9.1 |
| matplotlib | 3.11.2 |
| pillow | 13.0.0 |

```powershell
cd D:\ecnu\当代人工智能\lab3\lab3\lab3\solution
python -m pip install -r requirements.txt
```

> **Windows OpenMP 冲突**：若报 `OMP: Error #15: Initializing libiomp5md.dll...`，
> 说明 numpy 与 torch 链接了不同的 OpenMP 运行时。执行以下命令即可：
> ```powershell
> $env:KMP_DUPLICATE_LIB_OK="TRUE"
> ```
> 也可写进 PowerShell 配置文件 `$PROFILE` 长期生效。

### CPU 也能跑

代码对 CPU 完全兼容（`--device cpu`），但速度慢约 30 倍：SimpleCNN 单 epoch 约 50 s，
14 组完整对照实验预计需要 8–12 小时。

---

## 运行

### 1. 自检（推荐先跑，10 秒）

```powershell
cd solution
python smoke_test.py
```

验证数据划分、模型前向、训练循环、评估指标、全部可视化函数是否正常，
用随机张量代替真实数据集，无需下载。

### 2. 准备数据

```powershell
python prepare_data.py
```

首次运行自动下载 CIFAR-10（约 163MB）到 `solution/data/`，
并打印训练/验证/测试集规模与各类别分布。

> **网络慢时**：官方源实测仅 0.08 MB/s（需 30+ 分钟）。用断点续传工具更稳妥：
> ```powershell
> python download_cifar.py --list     # 测速
> python download_cifar.py            # 下载（支持中断续传）
> ```
> 已实测：fastai / pjreddie 镜像虽快（~5 MB/s），但提供的是 PNG 图片目录而非
> torchvision 所需的 pickle 批次文件，无法直接使用，故仍保留官方源。

### 3. 单次训练 + 评估

```powershell
# 基线 SimpleCNN
python main.py --model simple_cnn --epochs 30 --aug --device cuda

# ResNet18（CIFAR 适配版）
python main.py --model resnet18 --epochs 30 --aug --scheduler cosine --device cuda

# ResNet18 + SE 注意力（创新）
python main.py --model resnet18_se --epochs 30 --aug --device cuda

# ImageNet 预训练微调（最优配置）
python main.py --model pretrained_resnet18 --epochs 20 --lr 0.01 --aug --device cuda

# 强增强档位（+ ColorJitter + RandomErasing）
python main.py --model resnet18 --epochs 30 --aug --aug-level strong --device cuda

# 完整参数
python main.py --model resnet18 --epochs 30 --batch-size 128 --lr 0.05 \
    --optimizer sgd --scheduler cosine --weight-decay 5e-4 \
    --aug --dropout 0.1 --early-stop 8 --exp-name resnet18_final --device cuda
```

### 4. 对照实验（报告数据来源）

```powershell
python experiments.py --stage full --device cuda     # 14 组完整版，最终报告用
python experiments.py --stage quick --device cuda    # 15 epoch 快速版，先看趋势
python experiments.py --stage ablate --device cuda   # 仅消融实验 E1~E5
python experiments.py --stage arch --device cuda     # 仅架构对比 E6~E8
python experiments.py --stage enhance --device cuda # 仅训练策略对比 E9~E12
python experiments.py --stage augment --device cuda  # 仅增强策略对比 E13~E14
```

脚本会输出 `experiments_<stage>_summary.json` 和
`experiments_<stage>_table.md`（可直接粘进报告的 Markdown 表格）。

> Windows 控制台默认 GBK，若中文输出乱码，先执行 `$env:PYTHONIOENCODING="utf-8"`。

### 5. 训练进度监控

```powershell
python status.py            # 一次性查看
python status.py --watch 10 # 每 10 秒刷新（Ctrl+C 退出）
```

读取每个实验目录下的 `progress.json`，不受 stdout 缓冲影响，后台训练时也能看进度。

### 6. 补跑评估与可视化

若训练已完成但评估被中断（如手动 Ctrl+C），可加载已有权重补跑：

```powershell
python eval_checkpoint.py runs/E8_pretrained --device cuda
```

会重新生成 `test_predictions.npz`、混淆矩阵、每类准确率、误分类样本、
Grad-CAM、特征图等全部产物。

---

## 方法说明

### 数据集与划分

- CIFAR-10：60000 张 32×32 彩色图像，10 类
- 官方划分：50000 训练 + 10000 测试
- **本实验额外从 50000 训练集中随机划出 5000 作为验证集**，
  最终为 **45000 训练 / 5000 验证 / 10000 测试**
- 划分使用固定 `split_seed=42` 的随机置换，**可复现**；所有对照实验共享同一划分
- 类别分布由 `prepare_data.py` 打印，可论证划分均衡性

### 预处理

| 集合 | 变换 |
|---|---|
| 训练（增强开启） | `RandomCrop(32, padding=4)` → `RandomHorizontalFlip()` → `ToTensor()` → `Normalize()` |
| 训练（增强关闭）/ 验证 / 测试 | `ToTensor()` → `Normalize()` |

- `ToTensor()`：PIL 图像 → 张量，像素从 [0,255] 缩放到 [0,1]
- `Normalize(mean, std)`：按通道标准化到约 [-1,1]，加速收敛
- CIFAR-10 统计量：mean = (0.4914, 0.4822, 0.4465)，std = (0.2470, 0.2435, 0.2616)

**关键设计**：关闭增强时，训练集使用与测试集**完全相同**的变换，
保证消融实验中"增强与否"是唯一变量，对比才公平。

### 模型

| 模型 | 参数量 | 说明 |
|---|---|---|
| `simple_cnn` | 0.62M | 3 组 Conv-BN-ReLU-Pool + 2 层 FC |
| `resnet18` | 11.17M | CIFAR 适配版：conv1 改 3×3，移除 maxpool |
| `resnet18_se` | 11.26M | 每个残差块后加 SE 通道注意力 |
| `pretrained_resnet18` | 11.17M | ImageNet 权重，conv1 用原 7×7 中心裁剪并缩放 |

预训练微调策略：低层特征具有通用性，保留 ImageNet 权重初始化 conv1~layer4，
把 7×7/stride2 的 conv1 换成 3×3/stride1（用原权重中心 3×3 裁剪后乘 49/9 补偿），
并移除 maxpool，最后替换 fc 为 10 类输出。

### 数据增强档位

| 档位 | 变换 | 说明 |
|---|---|---|
| `basic` | RandomCrop(32, pad=4) + RandomHorizontalFlip() | 默认，CIFAR-10 上最有效的轻量增强 |
| `strong` | basic + ColorJitter(0.2/0.2/0.2/0.05) + RandomErasing(p=0.25) | 强增强，在容量大、欠正则化的模型上收益更明显 |

用 `--aug-level strong` 启用。

### 训练策略（可选组合）

- 优化器：SGD(momentum=0.9, nesterov) / Adam / AdamW
- 调度器：none / MultiStepLR / CosineAnnealingLR / OneCycleLR
- 正则化：Dropout、Weight Decay、Label Smoothing、数据增强
- 早停：基于验证集准确率，`patience` 可配
- **模型选择准则**：验证集准确率最优的 epoch（而非训练损失最低）

---

## 实测性能（本机：RTX 4070 Laptop GPU，16 逻辑核）

### 完整对照实验矩阵（14 组 × 30 epoch，GPU 总耗时约 68 分钟）

| 实验 | 模型 | 测试准确率 | 参数量 | 耗时(min) |
|---|---|---|---|---|
| E1_baseline | simple_cnn | 75.29% | 0.62M | 1.5 |
| E2_bn | simple_cnn | 76.88% | 0.62M | 1.6 |
| E3_bn_aug | simple_cnn | 76.88% | 0.62M | 1.6 |
| E4_bn_aug_drop | simple_cnn | 79.05% | 0.62M | 1.6 |
| E5_full | simple_cnn | 83.00% | 0.62M | 1.6 |
| E6_resnet18 | resnet18 | 85.67% | 11.17M | 11.1 |
| E7_resnet18_se | resnet18_se | 84.89% | 11.26M | 13.4 |
| **E8_pretrained** | pretrained_resnet18 | **94.39%** | 11.17M | 12.0 |
| E9_scheduler_step | simple_cnn | 81.01% | 0.62M | 1.5 |
| E10_label_smoothing | simple_cnn | 83.51% | 0.62M | 1.7 |
| E11_earlystop | simple_cnn | 83.00% | 0.62M | 1.6 |
| E12_adamw | simple_cnn | 73.29% | 0.62M | 1.7 |
| E13_strong_aug | simple_cnn | 83.00% | 0.62M | 1.7 |
| E14_resnet18_strong | resnet18 | 86.15% | 11.17M | 12.7 |

- **GPU 相比 CPU 提速约 30 倍**：SimpleCNN 单 epoch 1.6 s（CPU 约 50 s）
- ResNet18 单 epoch 约 24 s

### CPU 性能参考（16 逻辑核）

- SimpleCNN 单 epoch 约 50 s，30 epoch 约 25 分钟
- 14 组完整对照实验预计 **8–12 小时**

> 建议：优先用 GPU（`--device cuda` 或默认的 `--device auto`）。

### 调参建议（基于实测）

| 场景 | 推荐配置 |
|---|---|
| SimpleCNN + SGD | lr=0.05, momentum=0.9, wd=5e-4, cosine 调度 |
| ResNet18 + SGD | lr=0.05, momentum=0.9, wd=5e-4, cosine 调度, dropout=0.0~0.1 |
| 预训练微调 | lr=0.01（比从头训练小一个量级），cosine 调度，**最佳 epoch 常在 12 左右** |
| 强增强 | `--aug-level strong`（+ ColorJitter + RandomErasing），容量大的模型上收益更明显 |
| AdamW | lr=1e-4 ~ 3e-4（**不要用 1e-3**，实测 73.29% 明显欠收敛） |

---

## 可复现性

- `set_seed()` 同时固定 numpy / torch / CUDA 随机源
- `cudnn.deterministic = True`、`benchmark = False`
- 数据划分由固定 seed 决定，每次运行完全一致
- 所有实验配置、每 epoch 记录、逐样本预测均落盘为 JSON/NPZ

---

## 报告建议（数据来源标注）

| 报告章节 | 数据来源 |
|---|---|
| 数据集划分表 | `prepare_data.py` 输出 / `history.json` 的 config |
| 模型结构与参数量 | `summary.json` 的 `num_params` |
| 训练曲线 | `runs/*/curves.png` |
| 学习率调度效果 | `runs/*/lr_schedule.png` |
| 测试集总准确率 | `runs/*/summary.json` 的 `test_acc` |
| 混淆矩阵 | `runs/*/confusion_matrix.png`、`test_confusion_matrix.txt` |
| 每类准确率 | `runs/*/per_class_accuracy.png`、`test_report.txt` |
| 误分类分析 | `runs/*/misclassified_samples.png` + `top_confusions` 输出 |
| 消融实验 | `experiments_full_table.md` |
| 可解释性分析 | `runs/*/grad_cam.png`、`feature_maps.png` |
