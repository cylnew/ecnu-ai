"""快速自检：验证数据管道、模型前向、训练循环、评估与可视化全链路可用。

运行：python smoke_test.py
不下载完整数据集也能检查大部分逻辑（使用随机张量代替）。
"""

from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import torch

from dataset import CIFAR10_CLASSES, build_dataloaders, set_seed, split_train_val
from evaluate import (classification_report, confusion_matrix, overall_metrics,
                      per_class_metrics, top_confusions)
from models import build_model, count_parameters
from train import TrainConfig, Trainer
from visualize import (plot_class_accuracy, plot_confusion_matrix,
                       plot_grad_cam, plot_learning_curves, plot_misclassified)


def check(label: str, ok: bool, extra: str = "") -> None:
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {label}" + (f"  ({extra})" if extra else ""))


def main() -> None:
    set_seed(0)
    tmp = tempfile.mkdtemp(prefix="cifar_smoke_")
    print(f"临时目录: {tmp}\n")

    # ---- 1. 划分逻辑 ----
    targets = list(range(10)) * 5000
    tr_idx, va_idx = split_train_val(targets, 5000, seed=42)
    check("训练/验证划分大小", len(tr_idx) == 45000 and len(va_idx) == 5000,
          f"train={len(tr_idx)}, val={len(va_idx)}")
    check("划分无重叠", len(set(tr_idx.tolist()) & set(va_idx.tolist())) == 0)
    check("划分覆盖全集", len(set(tr_idx.tolist()) | set(va_idx.tolist())) == 50000)
    # 可复现性
    tr2, _ = split_train_val(targets, 5000, seed=42)
    check("划分可复现", np.array_equal(tr_idx, tr2))

    # ---- 2. 模型前向 ----
    x = torch.randn(4, 3, 32, 32)
    for name in ["simple_cnn", "resnet18", "resnet18_se"]:
        m = build_model(name, num_classes=10, dropout=0.5)
        y = m(x)
        check(f"模型 {name} 前向", y.shape == (4, 10),
              f"params={count_parameters(m):,}")

    # ---- 3. 训练循环（用随机数据，不下载数据集）----
    from torch.utils.data import DataLoader, TensorDataset

    fake_x = torch.randn(128, 3, 32, 32)
    fake_y = torch.randint(0, 10, (128,))
    fake_loader = DataLoader(TensorDataset(fake_x, fake_y), batch_size=32)
    fake_test = DataLoader(TensorDataset(fake_x, fake_y), batch_size=32)

    cfg = TrainConfig(model="simple_cnn", epochs=2, batch_size=32, lr=0.01,
                      output_dir=tmp, exp_name="smoke", num_workers=0)
    trainer = Trainer(cfg, fake_loader, fake_loader, fake_test)
    hist = trainer.fit(verbose=False)
    check("训练循环完成", len(hist) == 2, f"val_acc={trainer.best_val_acc:.4f}")
    check("历史已保存", os.path.exists(os.path.join(trainer.out_dir, "history.json")))

    metrics = trainer.evaluate_test()
    check("测试集评估", "test_acc" in metrics, f"acc={metrics['test_acc']:.4f}")

    # ---- 4. 评估指标 ----
    matrix = confusion_matrix(npz_targets := np.random.randint(0, 10, 200),
                              np.random.randint(0, 10, 200))
    check("混淆矩阵形状", matrix.shape == (10, 10))
    check("混淆矩阵总和", matrix.sum() == 200)
    ov = overall_metrics(matrix)
    check("总体准确率范围", 0.0 <= ov["overall_accuracy"] <= 1.0,
          f"acc={ov['overall_accuracy']:.4f}")
    pc = per_class_metrics(matrix)
    check("每类指标数量", len(pc) == 10)
    report = classification_report(matrix)
    check("分类报告生成", "precision" in report and "recall" in report)
    tc = top_confusions(matrix, top_k=5)
    check("混淆对排序", len(tc) > 0 and tc[0][2] >= tc[-1][2])

    # ---- 5. 可视化 ----
    p1 = plot_learning_curves([h.__dict__ for h in hist],
                              os.path.join(tmp, "curves.png"))
    check("学习曲线图", os.path.exists(p1) and os.path.getsize(p1) > 0)
    p2 = plot_confusion_matrix(matrix, os.path.join(tmp, "cm.png"))
    check("混淆矩阵图", os.path.exists(p2) and os.path.getsize(p2) > 0)
    p3 = plot_class_accuracy(pc, os.path.join(tmp, "pca.png"))
    check("每类准确率图", os.path.exists(p3) and os.path.getsize(p3) > 0)

    # 误分类样本图（用随机图像模拟）
    from dataset import denormalize
    fake_samples = [{
        "true_label": int(np.random.randint(0, 10)),
        "pred_label": int(np.random.randint(0, 10)),
        "confidence": 0.5,
        "image": denormalize(fake_x[0]),
    } for _ in range(8)]
    p4 = plot_misclassified(fake_samples, os.path.join(tmp, "wrong.png"))
    check("误分类样本图", os.path.exists(p4) and os.path.getsize(p4) > 0)

    # Grad-CAM
    p5 = plot_grad_cam(trainer.model, fake_x[:4], fake_y[:4].tolist(),
                       os.path.join(tmp, "cam.png"))
    check("Grad-CAM 图", os.path.exists(p5) and os.path.getsize(p5) > 0)

    # ---- 6. 调度器 ----
    for sched in ["none", "step", "cosine"]:
        c = TrainConfig(model="simple_cnn", epochs=3, scheduler=sched,
                        output_dir=tmp, exp_name=f"smoke_{sched}", num_workers=0)
        t = Trainer(c, fake_loader, fake_loader, fake_test)
        t.fit(verbose=False)
        check(f"调度器 {sched}", len(t.history) == 3)

    print("\n全部自检完成。")
    print("提示：真实数据集请运行 python main.py --model simple_cnn --epochs 1")


if __name__ == "__main__":
    main()
