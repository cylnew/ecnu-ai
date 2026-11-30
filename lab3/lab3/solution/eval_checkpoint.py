"""补跑测试集评估：为训练已完成但评估被中断的实验生成缺失产物。

用法：
    python eval_checkpoint.py runs/E2_bn

读取 <exp>/history.json 获取配置，加载 best_model.pth，
在测试集上评估并生成 test_predictions.npz / test_metrics.json /
test_report.txt / 混淆矩阵图 / 学习曲线图 / 每类准确率图。
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn

from dataset import LoaderConfig, build_dataloaders, set_seed
from evaluate import (collect_misclassified, confusion_matrix, per_class_metrics,
                      save_report, top_confusions)
from models import build_model
from visualize import (plot_class_accuracy, plot_confusion_matrix,
                       plot_feature_maps, plot_grad_cam, plot_learning_curves,
                       plot_lr_schedule, plot_misclassified)


def main() -> None:
    parser = argparse.ArgumentParser(description="补跑测试集评估")
    parser.add_argument("exp_dir", help="实验目录，如 runs/E2_bn")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--device", default="auto",
                        help="评估设备：auto / cuda / cpu")
    parser.add_argument("--skip-gradcam", action="store_true", help="跳过 Grad-CAM")
    args = parser.parse_args()

    torch.set_num_threads(args.threads or (os.cpu_count() or 4))

    with open(os.path.join(args.exp_dir, "history.json"), encoding="utf-8") as f:
        hist = json.load(f)
    cfg = hist["config"]
    set_seed(cfg.get("seed", 42))

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)

    print(f"实验: {cfg.get('exp_name')} | 模型: {cfg['model']} | "
          f"参数量: {hist.get('num_params', '?'):,} | 设备: {device_name}")
    print(f"训练最佳验证准确率: {hist.get('best_val_acc', 0):.4f} "
          f"(@epoch {hist.get('best_epoch', '?')})")

    model = build_model(
        cfg["model"],
        num_classes=cfg.get("num_classes", 10),
        dropout=cfg.get("dropout", 0.5),
        pretrained=cfg.get("pretrained", False),
        use_bn=cfg.get("use_bn", True),
    ).to(device)
    ckpt = torch.load(os.path.join(args.exp_dir, "best_model.pth"),
                      map_location=device, weights_only=True)
    model.load_state_dict(ckpt)
    model.eval()

    loader_cfg = LoaderConfig(batch_size=128, num_workers=args.num_workers,
                              seed=42, val_size=5000)
    _, _, test_loader, _ = build_dataloaders(loader_cfg, use_aug=False, download=True)

    criterion = nn.CrossEntropyLoss()
    running_loss, correct, total = 0.0, 0, 0
    all_preds, all_targets = [], []
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            running_loss += loss.item() * targets.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)
            all_preds.append(preds.cpu())
            all_targets.append(targets.cpu())
    test_loss = running_loss / total
    test_acc = correct / total
    preds = torch.cat(all_preds).numpy()
    targets = torch.cat(all_targets).numpy()
    print(f"测试集准确率: {test_acc:.4f} | 测试集损失: {test_loss:.4f}")

    np.savez(os.path.join(args.exp_dir, "test_predictions.npz"),
             preds=preds, targets=targets)
    matrix = confusion_matrix(targets, preds)
    save_report(matrix, args.exp_dir, prefix="test")

    print("\n每类准确率 (Recall):")
    for m in per_class_metrics(matrix):
        print(f"  {m['class_name']:<12} acc {m['recall']:.4f}  f1 {m['f1']:.4f}")

    print("\n最容易混淆的类别对 (真实 -> 预测):")
    for t, p, c in top_confusions(matrix, top_k=8):
        print(f"  {t:<12} -> {p:<12} {c}")

    history = hist.get("history", [])
    if history:
        plot_learning_curves(history,
                             os.path.join(args.exp_dir, "curves.png"),
                             title=f"{cfg.get('exp_name', '')}")
        plot_lr_schedule(history, os.path.join(args.exp_dir, "lr_schedule.png"))
    plot_confusion_matrix(matrix,
                          os.path.join(args.exp_dir, "confusion_matrix.png"),
                          title=f"{cfg.get('exp_name', '')}")
    plot_confusion_matrix(matrix,
                          os.path.join(args.exp_dir, "confusion_matrix_normalized.png"),
                          normalize=True,
                          title=f"{cfg.get('exp_name', '')} (Normalized by Row)")
    plot_class_accuracy(per_class_metrics(matrix),
                        os.path.join(args.exp_dir, "per_class_accuracy.png"))

    # 误分类样本可视化
    wrong = collect_misclassified(test_loader, model, device, max_samples=32)
    if wrong:
        plot_misclassified(wrong, os.path.join(args.exp_dir, "misclassified_samples.png"),
                           title=f"{cfg.get('exp_name', '')} - Misclassified Samples")
        print(f"误分类样本可视化: {len(wrong)} 个样本")

    # Grad-CAM 与特征图可视化
    if not args.skip_gradcam:
        try:
            batch = next(iter(test_loader))
            images, labels = batch
            n_cam = min(6, images.shape[0])
            plot_grad_cam(model, images[:n_cam], labels[:n_cam].tolist(),
                          os.path.join(args.exp_dir, "grad_cam.png"))
            layer_name = "layer1" if cfg["model"].startswith("resnet") or \
                cfg["model"].startswith("pretrained") else "features"
            plot_feature_maps(model, images[:1], os.path.join(args.exp_dir, "feature_maps.png"),
                              layer_name=layer_name)
            print("Grad-CAM / 特征图可视化完成")
        except Exception as exc:  # noqa: BLE001 - 可视化失败不应中断评估
            print(f"可视化跳过: {exc}")

    print(f"\n产物已写入: {args.exp_dir}")


if __name__ == "__main__":
    main()
