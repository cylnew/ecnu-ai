"""对照/消融实验一键脚本：一次跑完报告所需的全部对比数据。

用法：
    python experiments.py --stage quick     # 快速版（15 epoch，用于早期验证）
    python experiments.py --stage full      # 完整版（30 epoch，用于最终报告数据）
    python experiments.py --stage ablate    # 仅消融实验
    python experiments.py --stage arch      # 仅架构对比
    python experiments.py --stage enhance   # 仅训练策略对比

所有实验共享同一份 45000/5000 划分（split_seed=42），保证对比公平。
结果写入 runs/ 目录，每个实验一个子目录，含 history.json / summary.json / 图表。
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import List

import numpy as np
import torch

from dataset import LoaderConfig, build_dataloaders, set_seed
from evaluate import confusion_matrix, overall_metrics, per_class_metrics, save_report
from train import TrainConfig, Trainer
from visualize import plot_confusion_matrix, plot_learning_curves


# --------------------------------------------------------------------------- #
# 实验定义
# --------------------------------------------------------------------------- #
def build_experiments(stage: str, device: str = "cuda") -> List[tuple]:
    """返回 [(实验名, 说明, TrainConfig 覆盖项), ...]。

    覆盖项以字典形式给出，最终与基础配置合并。
    """
    base = dict(
        epochs=30 if stage == "full" else 15,
        batch_size=128,
        lr=0.05,
        momentum=0.9,
        weight_decay=5e-4,
        optimizer="sgd",
        scheduler="cosine",
        dropout=0.5,
        use_bn=True,           # 只有 E1_baseline 会覆盖为 False
        seed=42,
        device=device,
        use_aug=False,
        num_workers=4,
        output_dir="runs",
    )

    experiments = []

    if stage in ("full", "quick", "ablate"):
        # ---- E1: 消融实验 —— 逐项叠加改进，验证每项的贡献 ----
        experiments.append((
            "E1_baseline", "基线：SimpleCNN，无 BN、无增强、无调度",
            {**base, "model": "simple_cnn", "dropout": 0.0, "scheduler": "none",
             "use_aug": False, "use_bn": False},
        ))
        experiments.append((
            "E2_bn", "E1 + BatchNorm（模型自带 BN，去掉 Dropout）",
            {**base, "model": "simple_cnn", "dropout": 0.0, "scheduler": "none", "use_aug": False},
        ))
        experiments.append((
            "E3_bn_aug", "E2 + 数据增强（RandomCrop + HorizontalFlip）",
            {**base, "model": "simple_cnn", "dropout": 0.0, "scheduler": "none", "use_aug": True},
        ))
        experiments.append((
            "E4_bn_aug_drop", "E3 + Dropout(0.5)",
            {**base, "model": "simple_cnn", "dropout": 0.5, "scheduler": "none", "use_aug": True},
        ))
        experiments.append((
            "E5_full", "E4 + 余弦退火学习率调度（最终基线模型）",
            {**base, "model": "simple_cnn", "dropout": 0.5, "scheduler": "cosine", "use_aug": True},
        ))

    if stage in ("full", "quick", "arch"):
        # ---- E2: 架构对比 ----
        experiments.append((
            "E6_resnet18", "架构对比：ResNet18 (CIFAR版)，无预训练",
            {**base, "model": "resnet18", "dropout": 0.0, "scheduler": "cosine", "use_aug": True},
        ))
        experiments.append((
            "E7_resnet18_se", "架构对比：ResNet18 + SE 通道注意力（创新）",
            {**base, "model": "resnet18_se", "dropout": 0.0, "scheduler": "cosine", "use_aug": True},
        ))
        experiments.append((
            "E8_pretrained", "预训练微调：ImageNet ResNet18 迁移到 CIFAR-10",
            {**base, "model": "pretrained_resnet18", "dropout": 0.1, "lr": 0.01,
             "scheduler": "cosine", "use_aug": True},
        ))

    if stage in ("full", "quick", "enhance"):
        # ---- E3: 训练策略对比（固定模型，只变优化策略）----
        exp_name = "E5_full"
        experiments.append((
            "E9_scheduler_step", "优化策略对比：MultiStepLR 替代 CosineAnnealingLR",
            {**base, "model": "simple_cnn", "dropout": 0.5, "scheduler": "step", "use_aug": True},
        ))
        experiments.append((
            "E10_label_smoothing", "优化策略对比：Label Smoothing (0.1) 正则化",
            {**base, "model": "simple_cnn", "dropout": 0.5, "scheduler": "cosine",
             "use_aug": True, "label_smoothing": 0.1},
        ))
        experiments.append((
            "E11_earlystop", "优化策略对比：早停（patience=5）",
            {**base, "model": "simple_cnn", "dropout": 0.5, "scheduler": "cosine",
             "use_aug": True, "early_stop_patience": 5},
        ))
        experiments.append((
            "E12_adamw", "优化策略对比：AdamW + OneCycleLR",
            {**base, "model": "simple_cnn", "dropout": 0.5, "optimizer": "adamw", "lr": 0.001,
             "scheduler": "onecycle", "use_aug": True},
        ))

    if stage in ("full", "quick", "augment"):
        # ---- E4: 数据增强策略对比（固定模型，只变增强强度）----
        experiments.append((
            "E13_strong_aug", "增强策略对比：强增强（+ColorJitter + RandomErasing）",
            {**base, "model": "simple_cnn", "dropout": 0.5, "scheduler": "cosine",
             "use_aug": True, "aug_level": "strong"},
        ))
        experiments.append((
            "E14_resnet18_strong", "增强策略对比：ResNet18 + 强增强（创新组合）",
            {**base, "model": "resnet18", "dropout": 0.1, "scheduler": "cosine",
             "use_aug": True, "aug_level": "strong"},
        ))

    return experiments


# --------------------------------------------------------------------------- #
# 执行
# --------------------------------------------------------------------------- #
def run_one(name: str, desc: str, overrides: dict) -> dict:
    """跑单个实验并返回汇总结果。

    每个实验按自身的 use_aug 独立构造 DataLoader，但划分种子固定为 42，
    因此训练/验证子集的样本划分在所有实验间完全一致，对比公平。
    之前共用一份带增强 loader 的写法会让 E1/E2 名义无增强实则有增强，现已修正。
    """
    cfg = TrainConfig(**overrides)
    cfg.exp_name = name
    cfg.notes = desc

    print("\n" + "=" * 78)
    print(f"实验 {name}: {desc}")
    print("=" * 78)

    loader_cfg = LoaderConfig(
        batch_size=overrides.get("batch_size", 128),
        num_workers=overrides.get("num_workers", 4),
        seed=42,
        val_size=5000,
    )
    train_loader, val_loader, test_loader, _ = build_dataloaders(
        loader_cfg, use_aug=overrides.get("use_aug", False), download=True,
        aug_level=overrides.get("aug_level", "basic"),
    )
    trainer = Trainer(cfg, train_loader, val_loader, test_loader)

    t0 = time.time()
    trainer.fit()
    elapsed = time.time() - t0

    metrics = trainer.evaluate_test()
    npz = np.load(os.path.join(trainer.out_dir, "test_predictions.npz"))
    matrix = confusion_matrix(npz["targets"], npz["preds"])
    overall = save_report(matrix, trainer.out_dir, prefix="test")

    hist = [h.__dict__ for h in trainer.history]
    plot_learning_curves(hist, os.path.join(trainer.out_dir, "curves.png"), title=f"{name}")
    plot_confusion_matrix(matrix, os.path.join(trainer.out_dir, "confusion_matrix.png"),
                          title=f"{name}")

    result = {
        "exp_name": name,
        "description": desc,
        "model": cfg.model,
        "test_acc": metrics["test_acc"],
        "test_loss": metrics["test_loss"],
        "best_val_acc": metrics["best_val_acc"],
        "best_epoch": metrics["best_epoch"],
        "num_params": metrics["num_params"],
        "epochs_run": len(trainer.history),
        "train_time_min": round(elapsed / 60, 2),
        "use_aug": cfg.use_aug,
        "aug_level": cfg.aug_level,
        "scheduler": cfg.scheduler,
        "optimizer": cfg.optimizer,
        "dropout": cfg.dropout,
        "use_bn": cfg.use_bn,
        "label_smoothing": cfg.label_smoothing,
        "early_stop_patience": cfg.early_stop_patience,
        "overall": overall,
        "per_class": per_class_metrics(matrix),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="CIFAR-10 对照实验")
    parser.add_argument("--stage", default="quick",
                        choices=["quick", "full", "ablate", "arch", "enhance", "augment"])
    parser.add_argument("--output", default="runs")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--device", default="auto",
                        help="训练设备：auto / cuda / cpu（auto 表示有 GPU 就用 GPU）")
    parser.add_argument("--only", default="", help="只跑指定实验名，逗号分隔")
    args = parser.parse_args()

    torch.set_num_threads(args.threads or (os.cpu_count() or 4))

    # 解析设备：auto 时优先使用 CUDA
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    experiments = build_experiments(args.stage, device=device)
    if args.only:
        wanted = {s.strip() for s in args.only.split(",")}
        experiments = [e for e in experiments if e[0] in wanted]

    if not experiments:
        print("没有匹配的实验。")
        return

    print(f"实验阶段: {args.stage} | 共 {len(experiments)} 个实验 | 设备: {device}")
    print("数据划分: 45000 训练 / 5000 验证 / 10000 测试 (split_seed=42，各实验一致)")

    results = []
    for name, desc, overrides in experiments:
        set_seed(overrides.get("seed", 42))
        overrides = dict(overrides)
        overrides["output_dir"] = args.output
        try:
            result = run_one(name, desc, overrides)
            results.append(result)
        except Exception as exc:  # noqa: BLE001 - 单个实验失败不应中断全部
            print(f"实验 {name} 失败: {exc}")
            continue

    # ---- 汇总 ----
    summary_path = os.path.join(args.output, f"experiments_{args.stage}_summary.json")
    os.makedirs(args.output, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 78)
    print("实验汇总")
    print("=" * 78)
    print(f"{'实验名':<24}{'模型':<22}{'测试准确率':<12}{'参数量':<14}{'耗时(分)':<10}")
    for r in results:
        print(f"{r['exp_name']:<24}{r['model']:<22}"
              f"{r['test_acc']:.4f}{'':<4}{r['num_params']:>12,}{'':<2}"
              f"{r['train_time_min']:>7.1f}")

    best = max(results, key=lambda r: r["test_acc"]) if results else None
    if best:
        print(f"\n最佳实验: {best['exp_name']}  测试准确率 {best['test_acc']:.4f}")
    print(f"汇总文件: {summary_path}")

    # 生成 Markdown 表格，方便直接粘进实验报告
    md_path = os.path.join(args.output, f"experiments_{args.stage}_table.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(f"# 对照实验汇总（{args.stage}）\n\n")
        f.write("| 实验名 | 模型 | 说明 | 测试准确率 | 最佳验证准确率 | 参数量 | 训练耗时(min) |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        for r in results:
            f.write(f"| {r['exp_name']} | {r['model']} | {r['description']} | "
                    f"**{r['test_acc']:.4f}** | {r['best_val_acc']:.4f} | "
                    f"{r['num_params']:,} | {r['train_time_min']:.1f} |\n")
    print(f"Markdown 表格: {md_path}")


if __name__ == "__main__":
    main()
