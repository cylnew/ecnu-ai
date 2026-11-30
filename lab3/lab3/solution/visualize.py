"""可视化模块：学习曲线、混淆矩阵热力图、误分类样本、Grad-CAM。

所有函数均把图片保存到指定目录（不依赖 plt.show），便于在无图形界面的
环境下运行，也便于直接插入实验报告。
"""

from __future__ import annotations

import os
from typing import List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")  # 无 GUI 环境下的后端，必须在导入 pyplot 之前设置
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from dataset import CIFAR10_CLASSES, denormalize

# 中文字体配置，避免图例中文显示为方块
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# --------------------------------------------------------------------------- #
# 学习曲线
# --------------------------------------------------------------------------- #
def plot_learning_curves(history: List[dict], out_path: str, title: str = "Training Curves") -> str:
    """绘制 loss 曲线与 accuracy 曲线（训练集 vs 验证集）。

    Args:
        history: 训练历史，每项含 epoch / train_loss / train_acc / val_loss / val_acc。
        out_path: 输出图片路径。
        title: 图标题。

    Returns:
        输出图片路径。
    """
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    train_acc = [h["train_acc"] for h in history]
    val_acc = [h["val_acc"] for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(epochs, train_loss, label="Train Loss", color="#e74c3c", linewidth=1.8)
    axes[0].plot(epochs, val_loss, label="Val Loss", color="#3498db", linewidth=1.8)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss Curve")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, train_acc, label="Train Acc", color="#e74c3c", linewidth=1.8)
    axes[1].plot(epochs, val_acc, label="Val Acc", color="#3498db", linewidth=1.8)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy Curve")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    # 让 y 轴从稍低处开始，便于看清变化趋势
    lo = max(0.0, min(min(train_acc), min(val_acc)) - 0.08)
    axes[1].set_ylim(lo, 1.0)

    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_lr_schedule(history: List[dict], out_path: str) -> str:
    """绘制学习率变化曲线（用于说明调度策略的效果）。"""
    epochs = [h["epoch"] for h in history]
    lrs = [h["lr"] for h in history]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(epochs, lrs, color="#8e44ad", linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning Rate")
    ax.set_title("Learning Rate Schedule")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------- #
# 混淆矩阵
# --------------------------------------------------------------------------- #
def plot_confusion_matrix(matrix: np.ndarray, out_path: str,
                          normalize: bool = False, title: str = "Confusion Matrix") -> str:
    """绘制混淆矩阵热力图。

    Args:
        matrix: 混淆矩阵 (C, C)。
        out_path: 输出路径。
        normalize: 是否按行归一化（每行和为 1，即每类召回率）。
        title: 图标题。
    """
    mat = matrix.astype(np.float64)
    if normalize:
        mat = mat / np.maximum(mat.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(mat, cmap="Blues")

    # 归一化时数值用百分比显示
    fmt = "{:.1%}" if normalize else "{:.0f}"
    threshold = mat.max() / 2.0 if mat.max() > 0 else 0.5

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            color = "white" if mat[i, j] > threshold else "black"
            ax.text(j, i, fmt.format(mat[i, j]), ha="center", va="center",
                    color=color, fontsize=9)

    ax.set_xticks(range(len(CIFAR10_CLASSES)))
    ax.set_yticks(range(len(CIFAR10_CLASSES)))
    ax.set_xticklabels(CIFAR10_CLASSES, rotation=45, ha="right")
    ax.set_yticklabels(CIFAR10_CLASSES)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------- #
# 误分类样本
# --------------------------------------------------------------------------- #
def plot_misclassified(samples: List[dict], out_path: str, n_cols: int = 8,
                       title: str = "Misclassified Samples") -> str:
    """可视化误分类样本网格。

    每张图下方标注：真实类别 -> 预测类别（置信度）。
    """
    if not samples:
        return out_path

    n = len(samples)
    n_rows = (n + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 1.55, n_rows * 1.75))

    axes_arr = np.atleast_1d(axes).ravel()
    for idx, ax in enumerate(axes_arr):
        ax.axis("off")
        if idx >= n:
            continue
        s = samples[idx]
        ax.imshow(s["image"])
        true_name = CIFAR10_CLASSES[s["true_label"]]
        pred_name = CIFAR10_CLASSES[s["pred_label"]]
        ax.set_title(f"{true_name}->{pred_name}\n({s['confidence']:.2f})",
                     fontsize=7.5, color="#c0392b")

    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_class_accuracy(per_class: List[dict], out_path: str,
                        title: str = "Per-Class Accuracy") -> str:
    """绘制每类准确率（召回率）柱状图。"""
    names = [m["class_name"] for m in per_class]
    recalls = [m["recall"] for m in per_class]
    f1s = [m["f1"] for m in per_class]

    x = np.arange(len(names))
    width = 0.38

    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(x - width / 2, recalls, width, label="Accuracy (Recall)", color="#3498db")
    ax.bar(x + width / 2, f1s, width, label="F1-Score", color="#2ecc71")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.0)
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------- #
# Grad-CAM
# --------------------------------------------------------------------------- #
def _find_target_layer(model: torch.nn.Module):
    """自动定位用于 Grad-CAM 的最后一个卷积层。

    优先取 layer4 的最后一个 BasicBlock 输出；找不到则退化为最后一个 Conv2d。
    """
    if hasattr(model, "layer4"):
        return list(model.layer4.children())[-1]
    conv_layers = [m for m in model.modules() if isinstance(m, torch.nn.Conv2d)]
    return conv_layers[-1] if conv_layers else None


def grad_cam(model: torch.nn.Module, image: torch.Tensor, target_layer=None,
             target_class: Optional[int] = None) -> np.ndarray:
    """计算 Grad-CAM 热力图。

    原理：
    1. 前向传播，保留目标卷积层的激活图 A (B, K, H, W)；
    2. 对目标类别求梯度，权重 w_k = 全局平均池化(grad_k)；
    3. CAM = ReLU(sum_k w_k * A_k)，再上采样到原图尺寸。

    Args:
        model: 待解释的模型。
        image: 形状 (1, 3, 32, 32) 的输入张量。
        target_layer: 指定的目标层，None 表示自动选择。
        target_class: 解释的目标类别，None 表示取模型预测类别。

    Returns:
        形状 (32, 32) 的归一化到 [0, 1] 的热力图。
    """
    if target_layer is None:
        target_layer = _find_target_layer(model)

    model.eval()
    # 输入必须与模型参数位于同一设备（CPU / CUDA），否则反向传播会报设备不一致
    device = next(model.parameters()).device
    image = image.clone().to(device)

    activations = None
    gradients = None

    def forward_hook(module, inputs, output):
        # 保留目标层的激活图，并挂载张量级反向钩子来捕获梯度
        nonlocal activations
        activations = output
        output.register_hook(save_gradient)

    def save_gradient(grad):
        # 张量级反向钩子的签名只接收一个梯度参数
        nonlocal gradients
        gradients = grad

    handle = target_layer.register_forward_hook(forward_hook)
    try:
        outputs = model(image)
        if target_class is None:
            target_class = int(outputs.argmax(dim=1).item())
        score = outputs[0, target_class]
        model.zero_grad()
        score.backward()
    finally:
        handle.remove()

    if activations is None or gradients is None:
        raise RuntimeError("Grad-CAM 失败：未能获取激活图或梯度")

    # 通道权重：梯度在空间维上的全局平均
    weights = gradients.mean(dim=[2, 3], keepdim=True)        # (1, K, 1, 1)
    cam = F.relu((weights * activations).sum(dim=1, keepdim=True))  # (1, 1, h, w)

    cam = F.interpolate(cam, size=image.shape[-2:], mode="bilinear", align_corners=False)
    cam = cam.squeeze().detach().cpu().numpy()
    cam = cam - cam.min()
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam


def plot_grad_cam(model: torch.nn.Module, images: torch.Tensor, labels: Sequence[int],
                  out_path: str, target_layer=None) -> str:
    """绘制 Grad-CAM 热力图并叠加到原图上。

    Args:
        model: 待解释模型。
        images: 形状 (N, 3, 32, 32) 的输入张量。
        labels: 对应的真实标签（用于图注）。
        out_path: 输出路径。
    """
    n = images.shape[0]
    # 统一到模型所在设备，避免 CPU/GPU 混用导致的张量设备不一致错误
    device = next(model.parameters()).device
    images = images.to(device)
    fig, axes = plt.subplots(2, n, figsize=(n * 2.2, 5.0))

    for i in range(n):
        single = images[i:i + 1]
        with torch.no_grad():
            pred = int(model(single).argmax(dim=1).item())
        cam = grad_cam(model, single, target_layer=target_layer)

        orig = denormalize(images[i].cpu())
        overlay = np.clip(0.5 * orig.astype(np.float32) / 255.0 + 0.5 * cam[..., None], 0, 1)

        axes[0, i].imshow(orig)
        axes[0, i].set_title(f"True: {CIFAR10_CLASSES[labels[i]]}", fontsize=8)
        axes[0, i].axis("off")

        axes[1, i].imshow(overlay)
        axes[1, i].set_title(f"Grad-CAM\nPred: {CIFAR10_CLASSES[pred]}", fontsize=8)
        axes[1, i].axis("off")

    fig.suptitle("Grad-CAM Visualization", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------- #
# 特征图可视化（辅助可解释性分析）
# --------------------------------------------------------------------------- #
def plot_feature_maps(model: torch.nn.Module, image: torch.Tensor, out_path: str,
                      layer_name: str = "layer1", max_channels: int = 16) -> str:
    """可视化某个卷积层输出的特征图（激活强度）。

    Args:
        model: 待解释模型。
        image: 形状 (1, 3, 32, 32) 的输入。
        out_path: 输出路径。
        layer_name: 要可视化的层名（如 'features' / 'layer1' / 'conv1'）。
        max_channels: 最多展示多少张特征图。
    """
    target_layer = None
    for name, module in model.named_modules():
        if name == layer_name:
            target_layer = module
            break
    if target_layer is None:
        raise ValueError(f"找不到层 {layer_name!r}")

    acts = {}
    handle = target_layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    model.eval()
    # 输入需与模型参数位于同一设备
    image = image.to(next(model.parameters()).device)
    with torch.no_grad():
        model(image)
    handle.remove()

    fmap = acts["a"][0].detach().cpu().numpy()   # (K, h, w)
    k = min(max_channels, fmap.shape[0])
    n_cols = 4
    n_rows = (k + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2.4, n_rows * 2.6))
    axes_arr = np.atleast_1d(axes).ravel()
    for i in range(len(axes_arr)):
        axes_arr[i].axis("off")
        if i >= k:
            continue
        fm = fmap[i]
        fm = (fm - fm.min()) / (fm.max() - fm.min() + 1e-8)
        axes_arr[i].imshow(fm, cmap="viridis")
        axes_arr[i].set_title(f"ch {i}", fontsize=8)

    fig.suptitle(f"Feature Maps - {layer_name}", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path
