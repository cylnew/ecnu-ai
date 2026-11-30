"""CIFAR-10 数据集：下载、训练/验证划分、数据增强、DataLoader 构造。

数据集官方地址：https://www.cs.toronto.edu/~kriz/cifar.html
规模：60000 张 32x32 彩色图像，10 类；官方划分为 50000 训练 + 10000 测试。
本模块从 50000 训练集中再随机划出 5000 作为验证集（45000 训练 / 5000 验证），
验证集用于调参（早停、最佳模型选择），测试集仅用于最终评估。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

# CIFAR-10 十个类别的名称，顺序与 torchvision 的 targets 一致
CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

# CIFAR-10 训练集各通道的均值与标准差（官方提供的统计量）
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)

# 数据集根目录：优先使用环境变量，默认放在 solution/data 下
DEFAULT_ROOT = os.environ.get(
    "CIFAR10_ROOT",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"),
)


def set_seed(seed: int) -> None:
    """固定所有随机源，保证实验可复现（评分细则明确要求结果可复现）。"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # cuDNN 确定性设置：牺牲一点速度换取同样的输入必得同样的输出
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@dataclass
class LoaderConfig:
    """DataLoader 相关配置。"""

    batch_size: int = 128
    num_workers: int = 4
    seed: int = 42
    val_size: int = 5000
    root: str = DEFAULT_ROOT


def build_transforms(use_aug: bool = False,
                     aug_level: str = "basic") -> Tuple[transforms.Compose, transforms.Compose]:
    """构造训练/测试两套预处理变换。

    Args:
        use_aug: 是否对训练集启用数据增强。
        aug_level: 增强强度档位，可选 'basic'（随机裁剪+水平翻转）/
            'strong'（在 basic 基础上加 ColorJitter + RandomErasing）。
            仅当 use_aug=True 时生效。

    Returns:
        (train_transform, test_transform) 二元组。
    """
    # 测试/验证集：只做 ToTensor + Normalize，保持与评估分布一致
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    if not use_aug:
        # 训练集不做增强时，也使用与测试集一致的变换，保证对照实验公平
        train_transform = test_transform
        return train_transform, test_transform

    # 训练集增强：随机裁剪（先补边再裁，等价于平移不变）+ 随机水平翻转
    # 这两种是 CIFAR-10 上最经典、最有效的轻量增强
    aug_ops = [
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
    ]
    if aug_level == "strong":
        # 强增强档位：颜色抖动提升颜色鲁棒性 + 随机擦除模拟遮挡
        aug_ops += [
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.15), value=0),
        ]

    train_transform = transforms.Compose(
        aug_ops + [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    return train_transform, test_transform


def split_train_val(targets, val_size: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """把 50000 张官方训练集划分为训练子集与验证子集（索引数组）。

    采用固定 seed 的随机置换划分，保证每次运行划分完全一致。

    Args:
        targets: 长度为 50000 的标签序列。
        val_size: 验证集大小。
        seed: 随机种子。

    Returns:
        (train_idx, val_idx) 两个 numpy 索引数组。
    """
    n = len(targets)
    if not 0 < val_size < n:
        raise ValueError(f"val_size 必须在 (0, {n}) 之间，当前为 {val_size}")

    rng = np.random.RandomState(seed)
    perm = rng.permutation(n)
    val_idx = perm[:val_size]
    train_idx = perm[val_size:]
    return np.sort(train_idx), np.sort(val_idx)


def build_dataloaders(
    cfg: LoaderConfig,
    use_aug: bool = False,
    download: bool = True,
    aug_level: str = "basic",
) -> Tuple[DataLoader, DataLoader, DataLoader, dict]:
    """构造训练/验证/测试三个 DataLoader。

    Args:
        cfg: DataLoader 配置。
        use_aug: 训练集是否启用数据增强。
        download: 数据集不存在时是否自动下载。
        aug_level: 增强强度档位（'basic' / 'strong'），仅在 use_aug=True 时生效。

    Returns:
        (train_loader, val_loader, test_loader, info)
        其中 info 记录划分大小与各类别分布，便于写入实验报告。
    """
    os.makedirs(cfg.root, exist_ok=True)
    train_transform, test_transform = build_transforms(use_aug=use_aug, aug_level=aug_level)

    # 官方训练集：外部 transform 传入，targets 在 __getitem__ 时返回
    full_train_set = datasets.CIFAR10(
        root=cfg.root, train=True, transform=train_transform, download=download
    )
    # 官方测试集：永远不做增强
    test_set = datasets.CIFAR10(
        root=cfg.root, train=False, transform=test_transform, download=download
    )

    train_idx, val_idx = split_train_val(full_train_set.targets, cfg.val_size, cfg.seed)
    train_set = Subset(full_train_set, train_idx.tolist())
    val_set = Subset(full_train_set, val_idx.tolist())

    # 验证集复用测试变换，避免增强带来的随机性干扰调参
    val_set.dataset.transform = test_transform

    g = torch.Generator()
    g.manual_seed(cfg.seed)

    # GPU 训练时启用 pin_memory，让主机内存到显存的拷贝走异步通道
    pin = torch.cuda.is_available()

    train_loader = DataLoader(
        train_set,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=pin,
        drop_last=False,
        generator=g,
        persistent_workers=cfg.num_workers > 0,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin,
        persistent_workers=cfg.num_workers > 0,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin,
        persistent_workers=cfg.num_workers > 0,
    )

    info = {
        "num_train": len(train_set),
        "num_val": len(val_set),
        "num_test": len(test_set),
        "val_size": cfg.val_size,
        "split_seed": cfg.seed,
        "use_aug": use_aug,
        "aug_level": aug_level if use_aug else "none",
        "classes": CIFAR10_CLASSES,
        # 训练/验证子集的类别分布，用于报告中论证划分是否均衡
        "train_class_dist": _class_distribution(full_train_set.targets, train_idx),
        "val_class_dist": _class_distribution(full_train_set.targets, val_idx),
    }
    return train_loader, val_loader, test_loader, info


def _class_distribution(targets, idx) -> list:
    """统计给定索引子集中每个类别的样本数量。"""
    counts = [0] * len(CIFAR10_CLASSES)
    for i in idx:
        counts[int(targets[i])] += 1
    return counts


def denormalize(img_tensor) -> "np.ndarray":
    """把归一化后的 CHW 张量还原为 HWC 的 uint8 图像（用于可视化）。

    Args:
        img_tensor: 形状 (C, H, W) 的张量，值域为归一化后的 float。

    Returns:
        形状 (H, W, C) 的 uint8 numpy 数组。
    """
    mean = torch.tensor(CIFAR10_MEAN).view(-1, 1, 1)
    std = torch.tensor(CIFAR10_STD).view(-1, 1, 1)
    img = img_tensor.cpu() * std + mean
    return (img.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype("uint8")
