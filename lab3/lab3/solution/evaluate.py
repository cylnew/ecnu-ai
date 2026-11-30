"""评估模块：混淆矩阵、每类准确率、总体指标、误分类样本收集。

输出的混淆矩阵、分类报告可直接用于实验报告中的结果分析章节。
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import CIFAR10_CLASSES


def confusion_matrix(y_true, y_pred, num_classes: int = 10) -> np.ndarray:
    """计算混淆矩阵。

    Args:
        y_true: 真实标签数组。
        y_pred: 预测标签数组。
        num_classes: 类别数。

    Returns:
        形状 (num_classes, num_classes) 的 int64 数组，元素 C[i, j] 表示
        真实为 i 却被预测为 j 的样本数。
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        matrix[t, p] += 1
    return matrix


def per_class_metrics(matrix: np.ndarray) -> List[dict]:
    """由混淆矩阵计算每类别的 precision / recall / f1。

    Recall 即"每类准确率"，即该类别样本中被正确识别的比例。
    """
    metrics = []
    for i in range(matrix.shape[0]):
        tp = matrix[i, i]
        fn = matrix[i].sum() - tp
        fp = matrix[:, i].sum() - tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        metrics.append({
            "class_id": i,
            "class_name": CIFAR10_CLASSES[i] if i < len(CIFAR10_CLASSES) else str(i),
            "precision": precision,
            "recall": recall,       # 每类准确率
            "f1": f1,
            "support": int(matrix[i].sum()),
            "correct": int(tp),
        })
    return metrics


def overall_metrics(matrix: np.ndarray) -> Dict[str, float]:
    """计算总体准确率、宏平均与加权平均指标。"""
    total = matrix.sum()
    correct = np.trace(matrix)

    metrics_list = per_class_metrics(matrix)
    recalls = np.array([m["recall"] for m in metrics_list])
    f1s = np.array([m["f1"] for m in metrics_list])
    supports = np.array([m["support"] for m in metrics_list], dtype=np.float64)

    return {
        "overall_accuracy": float(correct / total),
        "macro_precision": float(np.mean([m["precision"] for m in metrics_list])),
        "macro_recall": float(recalls.mean()),
        "macro_f1": float(f1s.mean()),
        "weighted_recall": float((recalls * supports).sum() / supports.sum()),
        "weighted_f1": float((f1s * supports).sum() / supports.sum()),
        "num_samples": int(total),
        "num_correct": int(correct),
    }


def classification_report(matrix: np.ndarray) -> str:
    """生成 sklearn 风格的文本分类报告。"""
    from sklearn.metrics import classification_report as sk_report

    y_true = []
    y_pred = []
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            y_true.extend([i] * matrix[i, j])
            y_pred.extend([j] * matrix[i, j])
    return sk_report(y_true, y_pred, target_names=CIFAR10_CLASSES, digits=4, zero_division=0)


def collect_misclassified(
    loader: DataLoader,
    model: torch.nn.Module,
    device: torch.device,
    max_samples: int = 40,
) -> List[dict]:
    """收集误分类样本，用于错误分析可视化。

    Args:
        loader: 测试集 DataLoader（transform 应为可反归一化的标准变换）。
        model: 已训练好的模型。
        device: 推理设备。
        max_samples: 最多收集多少个误分类样本。

    Returns:
        每项包含 true_label / pred_label / confidence / image 的字典列表。
    """
    from dataset import denormalize

    model.eval()
    samples = []

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)
            conf, preds = probs.max(dim=1)

            wrong = (preds.cpu() != targets)
            wrong_idx = wrong.nonzero(as_tuple=True)[0]

            for idx in wrong_idx.tolist():
                if len(samples) >= max_samples:
                    return samples
                samples.append({
                    "true_label": int(targets[idx]),
                    "pred_label": int(preds[idx].cpu()),
                    "confidence": float(conf[idx].cpu()),
                    "image": denormalize(inputs[idx].cpu()),
                })
    return samples


def save_report(matrix: np.ndarray, out_dir: str, prefix: str = "test") -> Dict[str, float]:
    """保存混淆矩阵与指标到文件，返回总体指标字典。"""
    os.makedirs(out_dir, exist_ok=True)

    overall = overall_metrics(matrix)
    per_class = per_class_metrics(matrix)

    np.savetxt(os.path.join(out_dir, f"{prefix}_confusion_matrix.txt"),
               matrix, fmt="%d", delimiter="\t")
    np.save(os.path.join(out_dir, f"{prefix}_confusion_matrix.npy"), matrix)

    payload = {
        "overall": overall,
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
    }
    with open(os.path.join(out_dir, f"{prefix}_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    report_text = classification_report(matrix)
    with open(os.path.join(out_dir, f"{prefix}_report.txt"), "w", encoding="utf-8") as f:
        f.write(report_text)

    return overall


def top_confusions(matrix: np.ndarray, top_k: int = 10) -> List[Tuple[str, str, int]]:
    """找出最容易混淆的类别对（真实 -> 预测），用于误差讨论。

    Args:
        matrix: 混淆矩阵。
        top_k: 返回前 k 对。

    Returns:
        [(真实类名, 预测类名, 样本数), ...]，按样本数降序。
    """
    pairs = []
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if i != j and matrix[i, j] > 0:
                pairs.append((CIFAR10_CLASSES[i], CIFAR10_CLASSES[j], int(matrix[i, j])))
    pairs.sort(key=lambda x: x[2], reverse=True)
    return pairs[:top_k]
