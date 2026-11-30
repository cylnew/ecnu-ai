"""模型定义：SimpleCNN 与 CIFAR 适配版 ResNet18。

- SimpleCNN：轻量基线模型，用于快速跑通流程并作为消融实验的对照基线。
- ResNet18 (CIFAR 版)：将 ImageNet 预训练 ResNet18 的首层 7x7 卷积 + 最大池化
  替换为 3x3 卷积（去掉最大池化），使其适配 32x32 的小分辨率输入。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# SimpleCNN
# --------------------------------------------------------------------------- #
class SimpleCNN(nn.Module):
    """一个结构清晰的三段式卷积网络。

    结构：3 组 (Conv-BN-ReLU-MaxPool) 逐层降采样，再接两层全连接分类。
    32x32 -> 16x16 -> 8x8 -> 4x4，展平后 3*4*4*64 = 3072 维输入分类器。
    """

    def __init__(self, num_classes: int = 10, dropout: float = 0.5, use_bn: bool = True):
        super().__init__()

        def conv_block(in_c: int, out_c: int) -> nn.Sequential:
            layers = [nn.Conv2d(in_c, out_c, kernel_size=3, padding=1)]
            if use_bn:
                layers.append(nn.BatchNorm2d(out_c))
            layers += [nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            return nn.Sequential(*layers)

        self.features = nn.Sequential(
            conv_block(3, 32),
            conv_block(32, 64),
            conv_block(64, 128),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


# --------------------------------------------------------------------------- #
# CIFAR 适配版 ResNet18
# --------------------------------------------------------------------------- #
class BasicBlock(nn.Module):
    """ResNet 的基本残差块（两个 3x3 卷积 + 快捷连接）。"""

    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        # 当通道数或空间尺寸变化时，用 1x1 卷积对齐形状
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes * self.expansion, 1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * self.expansion),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return F.relu(out)


class ResNetCIFAR(nn.Module):
    """针对 CIFAR-10 (32x32) 改造的 ResNet18。

    与 torchvision 的 ResNet18 区别：
    1. conv1 改为 3x3/stride1（而非 7x7/stride2）
    2. 移除 maxpool（保留 32x32 空间分辨率）
    3. 去掉 fc 前的 dropout（改为可选参数）
    """

    def __init__(self, num_classes: int = 10, dropout: float = 0.0):
        super().__init__()
        self.in_planes = 64

        self.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)

        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.fc = nn.Linear(512 * BasicBlock.expansion, num_classes)

        self._init_weights()

    def _make_layer(self, planes: int, num_blocks: int, stride: int) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(BasicBlock(self.in_planes, planes, s))
            self.in_planes = planes * BasicBlock.expansion
        return nn.Sequential(*layers)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.adaptive_avg_pool2d(out, 1).flatten(1)
        out = self.dropout(out)
        return self.fc(out)


# --------------------------------------------------------------------------- #
# 注意力机制模块（用于创新加分）
# --------------------------------------------------------------------------- #
class SEBlock(nn.Module):
    """Squeeze-and-Excitation 通道注意力模块。

    通过全局平均池化得到通道描述子，再用两层全连接学习通道权重，
    对通道做重标定，让网络自主决定强化或抑制哪些特征图。
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, C, H, W) -> (B, C, 1, 1) 全局描述子
        weight = self.fc(x.mean(dim=(2, 3), keepdim=True))
        return x * weight


class SEBasicBlock(nn.Module):
    """带 SE 通道注意力的残差块。"""

    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1, use_se: bool = True):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.se = SEBlock(planes) if use_se else nn.Identity()

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes * self.expansion, 1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * self.expansion),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out = out + self.shortcut(x)
        return F.relu(out)


class ResNetCIFARSE(nn.Module):
    """带 SE 注意力模块的 CIFAR 版 ResNet18（创新实验用）。"""

    def __init__(self, num_classes: int = 10, dropout: float = 0.0, use_se: bool = True):
        super().__init__()
        self.in_planes = 64

        self.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)

        self.layer1 = self._make_layer(64, 2, stride=1, use_se=use_se)
        self.layer2 = self._make_layer(128, 2, stride=2, use_se=use_se)
        self.layer3 = self._make_layer(256, 2, stride=2, use_se=use_se)
        self.layer4 = self._make_layer(512, 2, stride=2, use_se=use_se)

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.fc = nn.Linear(512, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, planes: int, num_blocks: int, stride: int, use_se: bool) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(SEBasicBlock(self.in_planes, planes, s, use_se=use_se))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.adaptive_avg_pool2d(out, 1).flatten(1)
        out = self.dropout(out)
        return self.fc(out)


# --------------------------------------------------------------------------- #
# 预训练模型适配
# --------------------------------------------------------------------------- #
def build_pretrained_resnet18(num_classes: int = 10, dropout: float = 0.0):
    """加载 ImageNet 预训练的 ResNet18，并改造为 CIFAR 适配版。

    策略：先用预训练权重初始化 conv1~layer4（这些权重来自 ImageNet，
    低层特征具有通用性），把 conv1 换成 3x3 后用原 7x7 权重的中心裁剪
    重新初始化，再替换 fc 为 10 类输出。

    Args:
        num_classes: 目标类别数。
        dropout: fc 前的 dropout 比例。

    Returns:
        改造好的 ResNet18 模型。
    """
    from torchvision.models import ResNet18_Weights, resnet18

    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)

    # conv1: 7x7/stride2 -> 3x3/stride1，用原权重中心 3x3 裁剪后按比例缩放
    old_conv1 = model.conv1.weight.data  # (64, 3, 7, 7)
    model.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
    model.conv1.weight.data = old_conv1[:, :, 2:5, 2:5] * (49.0 / 9.0)

    # 移除最大池化，保留 32x32 分辨率
    model.maxpool = nn.Identity()

    # 替换分类头
    model.fc = nn.Sequential(
        nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
        nn.Linear(model.fc.in_features, num_classes),
    )
    return model


# --------------------------------------------------------------------------- #
# 统一构建接口
# --------------------------------------------------------------------------- #
MODEL_REGISTRY = {
    "simple_cnn": SimpleCNN,
    "resnet18": ResNetCIFAR,
    "resnet18_se": ResNetCIFARSE,
}


def build_model(name: str, num_classes: int = 10, dropout: float = 0.5, pretrained: bool = False,
                use_bn: bool = True):
    """按名字构建模型。

    Args:
        name: 模型名，可选 'simple_cnn' / 'resnet18' / 'resnet18_se' / 'pretrained_resnet18'。
        num_classes: 类别数。
        dropout: dropout 比例。
        pretrained: 是否使用 ImageNet 预训练权重（仅对 pretrained_resnet18 有效）。
        use_bn: 是否在 SimpleCNN 中启用 BatchNorm（仅对 simple_cnn 有效，用于消融实验）。

    Returns:
        nn.Module 实例。
    """
    if name == "pretrained_resnet18":
        return build_pretrained_resnet18(num_classes=num_classes, dropout=dropout)
    if name not in MODEL_REGISTRY:
        raise ValueError(f"未知模型 {name!r}，可选: {list(MODEL_REGISTRY) + ['pretrained_resnet18']}")
    if name == "simple_cnn":
        return SimpleCNN(num_classes=num_classes, dropout=dropout, use_bn=use_bn)
    return MODEL_REGISTRY[name](num_classes=num_classes, dropout=dropout)


def count_parameters(model: nn.Module) -> int:
    """统计可训练参数量。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def describe_model(model: nn.Module) -> str:
    """生成模型结构摘要（写入实验报告用）。"""
    n_params = count_parameters(model)
    n_layers = sum(1 for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear)))
    return f"参数量: {n_params:,} ({n_params / 1e6:.2f}M), 卷积/全连接层数: {n_layers}"
