"""主入口：训练一个模型并在测试集上评估，产出报告所需的全部图表与数据。

用法示例：
    python main.py --model simple_cnn --epochs 30 --aug
    python main.py --model resnet18 --epochs 30 --aug --scheduler cosine --exp-name resnet18_cosine
    python main.py --model pretrained_resnet18 --epochs 20 --lr 0.01 --aug
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from dataset import LoaderConfig, build_dataloaders, set_seed
from evaluate import (collect_misclassified, confusion_matrix, overall_metrics,
                      per_class_metrics, save_report, top_confusions)
from train import TrainConfig, Trainer
from visualize import (plot_class_accuracy, plot_confusion_matrix,
                       plot_feature_maps, plot_grad_cam, plot_learning_curves,
                       plot_lr_schedule, plot_misclassified)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CIFAR-10 图像分类实验")

    # 模型
    parser.add_argument("--model", default="simple_cnn",
                        choices=["simple_cnn", "resnet18", "resnet18_se", "pretrained_resnet18"])
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--no-bn", action="store_true",
                        help="SimpleCNN 不使用 BatchNorm（消融实验用）")
    parser.add_argument("--pretrained", action="store_true",
                        help="使用 ImageNet 预训练权重（等价于 --model pretrained_resnet18）")

    # 数据
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--val-size", type=int, default=5000,
                        help="从 50000 训练集中划出的验证集大小")
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--aug", action="store_true", help="启用数据增强")
    parser.add_argument("--aug-level", default="basic", choices=["basic", "strong"],
                        help="增强档位：basic=裁剪+翻转，strong=再加 ColorJitter+RandomErasing")
    parser.add_argument("--data-root", default=None)

    # 训练
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--optimizer", default="sgd", choices=["sgd", "adam", "adamw"])
    parser.add_argument("--scheduler", default="cosine", choices=["none", "step", "cosine", "onecycle"])
    parser.add_argument("--early-stop", type=int, default=0, help="早停耐心值，0 表示不启用")
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto",
                        help="训练设备：auto / cuda / cpu（auto 表示有 GPU 就用 GPU）")
    parser.add_argument("--threads", type=int, default=0, help="0 表示使用默认线程数")

    # 输出
    parser.add_argument("--output-dir", default="runs")
    parser.add_argument("--exp-name", default="")
    parser.add_argument("--skip-gradcam", action="store_true", help="跳过 Grad-CAM 可视化")
    parser.add_argument("--notes", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # 线程数设置：CPU 训练时把物理核数用满能显著提速
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    else:
        import os as _os
        torch.set_num_threads(_os.cpu_count() or 4)

    # 设备解析：auto 时优先使用 CUDA
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"

    set_seed(args.seed)
    device = torch.device(device_name)

    # ------------------------------------------------------------------ #
    # 1. 数据
    # ------------------------------------------------------------------ #
    loader_cfg = LoaderConfig(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.split_seed,
        val_size=args.val_size,
        root=args.data_root or LoaderConfig().root,
    )
    print("正在准备数据集（首次运行会自动下载 CIFAR-10，约 170MB）...")
    train_loader, val_loader, test_loader, info = build_dataloaders(
        loader_cfg, use_aug=args.aug, download=True, aug_level=args.aug_level
    )
    print(f"训练集 {info['num_train']} | 验证集 {info['num_val']} | 测试集 {info['num_test']}")
    print(f"训练集类别分布: {info['train_class_dist']}")
    print(f"验证集类别分布: {info['val_class_dist']}")

    # ------------------------------------------------------------------ #
    # 2. 训练
    # ------------------------------------------------------------------ #
    model_name = "pretrained_resnet18" if args.pretrained else args.model
    cfg = TrainConfig(
        model=model_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        optimizer=args.optimizer,
        scheduler=args.scheduler,
        early_stop_patience=args.early_stop,
        dropout=args.dropout,
        use_bn=not args.no_bn,
        seed=args.seed,
        device=device_name,
        use_aug=args.aug,
        aug_level=args.aug_level,
        pretrained=args.pretrained,
        label_smoothing=args.label_smoothing,
        num_workers=args.num_workers,
        output_dir=args.output_dir,
        exp_name=args.exp_name,
        notes=args.notes,
    )

    t_start = time.time()
    trainer = Trainer(cfg, train_loader, val_loader, test_loader)
    history = trainer.fit()
    train_time = time.time() - t_start

    # ------------------------------------------------------------------ #
    # 3. 测试集评估
    # ------------------------------------------------------------------ #
    print("\n在测试集（10000 张）上评估...")
    test_metrics = trainer.evaluate_test()
    print(f"测试集准确率: {test_metrics['test_acc']:.4f} | "
          f"测试集损失: {test_metrics['test_loss']:.4f} | "
          f"最佳验证准确率: {test_metrics['best_val_acc']:.4f} (epoch {test_metrics['best_epoch']})")

    out_dir = trainer.out_dir
    npz = np.load(os.path.join(out_dir, "test_predictions.npz"))
    matrix = confusion_matrix(npz["targets"], npz["preds"])
    overall = save_report(matrix, out_dir, prefix="test")

    print("\n每类准确率 (Recall):")
    for m in per_class_metrics(matrix):
        print(f"  {m['class_name']:<12} acc {m['recall']:.4f}  f1 {m['f1']:.4f}  "
              f"support {m['support']}")

    print("\n最容易混淆的类别对 (真实 -> 预测):")
    for t, p, c in top_confusions(matrix, top_k=8):
        print(f"  {t:<12} -> {p:<12} {c}")

    # ------------------------------------------------------------------ #
    # 4. 可视化
    # ------------------------------------------------------------------ #
    print("\n生成可视化图表...")
    hist_dicts = [h.__dict__ for h in history]
    plot_learning_curves(hist_dicts, os.path.join(out_dir, "curves.png"),
                         title=f"{cfg.exp_name} - Learning Curves")
    plot_lr_schedule(hist_dicts, os.path.join(out_dir, "lr_schedule.png"))
    plot_confusion_matrix(matrix, os.path.join(out_dir, "confusion_matrix.png"),
                          title=f"{cfg.exp_name} - Confusion Matrix")
    plot_confusion_matrix(matrix, os.path.join(out_dir, "confusion_matrix_normalized.png"),
                          normalize=True, title="Confusion Matrix (Normalized by Row)")
    plot_class_accuracy(per_class_metrics(matrix),
                        os.path.join(out_dir, "per_class_accuracy.png"))

    # 误分类样本可视化
    wrong_samples = collect_misclassified(test_loader, trainer.model, device, max_samples=32)
    if wrong_samples:
        plot_misclassified(wrong_samples, os.path.join(out_dir, "misclassified_samples.png"))
        print(f"  误分类样本可视化: {len(wrong_samples)} 个样本")

    # Grad-CAM 可解释性分析
    if not args.skip_gradcam:
        try:
            batch = next(iter(test_loader))
            images, labels = batch
            n_cam = min(6, images.shape[0])
            plot_grad_cam(trainer.model, images[:n_cam], labels[:n_cam].tolist(),
                          os.path.join(out_dir, "grad_cam.png"))
            plot_feature_maps(trainer.model, images[:1], os.path.join(out_dir, "feature_maps.png"),
                              layer_name="layer1" if model_name.startswith("resnet") else "features")
            print("  Grad-CAM / 特征图可视化完成")
        except Exception as exc:  # noqa: BLE001 - 可视化失败不应中断主流程
            print(f"  可视化跳过：{exc}")

    # ------------------------------------------------------------------ #
    # 5. 汇总结果
    # ------------------------------------------------------------------ #
    summary = {
        "exp_name": cfg.exp_name,
        "config": cfg.__dict__,
        "num_params": test_metrics["num_params"],
        "train_time_sec": train_time,
        "best_val_acc": test_metrics["best_val_acc"],
        "best_epoch": test_metrics["best_epoch"],
        "test_acc": test_metrics["test_acc"],
        "test_loss": test_metrics["test_loss"],
        "overall_metrics": overall,
        "per_class": per_class_metrics(matrix),
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n{'=' * 78}")
    print(f"实验 {cfg.exp_name} 完成")
    print(f"  测试集准确率 : {test_metrics['test_acc']:.4f}")
    print(f"  参数量       : {test_metrics['num_params']:,}")
    print(f"  总训练时间   : {train_time / 60:.1f} 分钟")
    print(f"  产物目录     : {out_dir}")
    print(f"{'=' * 78}")


if __name__ == "__main__":
    main()
