"""训练引擎：训练循环、验证评估、学习率调度、早停、日志保存。

设计要点：
- 训练/验证严格分离：训练用 DataLoader 的 shuffle + 增强，验证用干净分布。
- 每个 epoch 记录 train/val 的 loss 与 accuracy，用于绘制学习曲线。
- 以 val accuracy 作为模型选择准则（而非 train loss），避免过拟合。
- 支持早停与学习率调度器，方便做优化策略对比实验。
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, asdict
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from models import build_model, count_parameters


@dataclass
class TrainConfig:
    """训练配置。所有字段均可在报告中作为"实验设置"表格的一行。"""

    model: str = "simple_cnn"
    epochs: int = 30
    batch_size: int = 128
    lr: float = 0.05
    momentum: float = 0.9
    weight_decay: float = 5e-4
    optimizer: str = "sgd"          # sgd | adam | adamw
    scheduler: str = "cosine"      # none | step | cosine | onecycle
    early_stop_patience: int = 0    # 0 表示不启用早停
    num_classes: int = 10
    dropout: float = 0.5
    use_bn: bool = True        # SimpleCNN 是否启用 BatchNorm（消融实验 E1 设为 False）
    seed: int = 42
    device: str = "cpu"
    use_aug: bool = False
    aug_level: str = "basic"      # 增强档位：basic | strong（仅 use_aug=True 时生效）
    pretrained: bool = False
    label_smoothing: float = 0.0    # >0 时使用 LabelSmoothingCrossEntropy
    num_workers: int = 4
    output_dir: str = "runs"
    exp_name: str = ""
    notes: str = ""


@dataclass
class EpochRecord:
    """单个 epoch 的训练结果。"""

    epoch: int
    train_loss: float
    train_acc: float
    val_loss: float
    val_acc: float
    lr: float
    epoch_time: float
    is_best: bool = False


class Trainer:
    """封装训练与评估流程。"""

    def __init__(self, cfg: TrainConfig, train_loader: DataLoader,
                 val_loader: DataLoader, test_loader: Optional[DataLoader] = None):
        self.cfg = cfg
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader

        self.device = torch.device(cfg.device)
        # GPU 训练时启用 cudnn 加速卷积
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
        self.model = build_model(
            cfg.model, num_classes=cfg.num_classes, dropout=cfg.dropout,
            pretrained=cfg.pretrained, use_bn=cfg.use_bn,
        ).to(self.device)

        self.criterion = self._build_criterion()
        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler()

        self.history: List[EpochRecord] = []
        self.best_val_acc = 0.0
        self.best_epoch = -1
        self.best_state = None
        self.early_stop_counter = 0

        # 输出目录
        self.exp_name = cfg.exp_name or f"{cfg.model}_seed{cfg.seed}"
        self.out_dir = os.path.join(cfg.output_dir, self.exp_name)
        os.makedirs(self.out_dir, exist_ok=True)
        self.ckpt_path = os.path.join(self.out_dir, "best_model.pth")

    # ------------------------------------------------------------------ #
    # 组件构建
    # ------------------------------------------------------------------ #
    def _build_criterion(self) -> nn.Module:
        if self.cfg.label_smoothing > 0:
            return nn.CrossEntropyLoss(label_smoothing=self.cfg.label_smoothing)
        return nn.CrossEntropyLoss()

    def _build_optimizer(self) -> optim.Optimizer:
        name = self.cfg.optimizer.lower()
        if name == "sgd":
            return optim.SGD(
                self.model.parameters(), lr=self.cfg.lr,
                momentum=self.cfg.momentum, weight_decay=self.cfg.weight_decay, nesterov=True,
            )
        if name == "adam":
            return optim.Adam(self.model.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)
        if name == "adamw":
            return optim.AdamW(self.model.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)
        raise ValueError(f"未知优化器 {self.cfg.optimizer!r}")

    def _build_scheduler(self):
        name = self.cfg.scheduler.lower()
        if name in ("none", ""):
            return None
        if name == "step":
            # 在 30% / 60% / 80% 的训练进度处衰减学习率
            return optim.lr_scheduler.MultiStepLR(
                self.optimizer,
                milestones=[max(int(self.cfg.epochs * f), 1) for f in (0.3, 0.6, 0.8)],
                gamma=0.1,
            )
        if name == "cosine":
            # 余弦退火：学习率从 lr 平滑降到接近 0
            return optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=self.cfg.epochs)
        if name == "onecycle":
            return optim.lr_scheduler.OneCycleLR(
                self.optimizer, max_lr=self.cfg.lr, epochs=self.cfg.epochs,
                steps_per_epoch=len(self.train_loader),
            )
        raise ValueError(f"未知调度器 {self.cfg.scheduler!r}")

    # ------------------------------------------------------------------ #
    # 单 epoch 训练 / 评估
    # ------------------------------------------------------------------ #
    def train_one_epoch(self, epoch: int) -> Tuple[float, float, float]:
        """跑一个训练 epoch，返回 (train_loss, train_acc, 耗时秒)。"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        t0 = time.time()

        for inputs, targets in self.train_loader:
            inputs = inputs.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)
            outputs = self.model(inputs)
            loss = self.criterion(outputs, targets)
            loss.backward()
            self.optimizer.step()

            running_loss += loss.item() * targets.size(0)
            correct += (outputs.argmax(dim=1) == targets).sum().item()
            total += targets.size(0)

        train_loss = running_loss / total
        train_acc = correct / total
        return train_loss, train_acc, time.time() - t0

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> Tuple[float, float, torch.Tensor, torch.Tensor]:
        """在给定 loader 上评估，返回 (loss, accuracy, preds, targets)。"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        all_preds = []
        all_targets = []

        for inputs, targets in loader:
            inputs = inputs.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)

            outputs = self.model(inputs)
            loss = self.criterion(outputs, targets)

            running_loss += loss.item() * targets.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)
            all_preds.append(preds.cpu())
            all_targets.append(targets.cpu())

        eval_loss = running_loss / total
        eval_acc = correct / total
        return eval_loss, eval_acc, torch.cat(all_preds), torch.cat(all_targets)

    # ------------------------------------------------------------------ #
    # 主训练循环
    # ------------------------------------------------------------------ #
    def fit(self, verbose: bool = True) -> List[EpochRecord]:
        """执行完整训练流程，返回历史记录列表。"""
        n_params = count_parameters(self.model)
        if verbose:
            print(f"实验名称: {self.exp_name}")
            print(f"模型: {self.cfg.model} | 参数量: {n_params:,}")
            print(f"优化器: {self.cfg.optimizer} (lr={self.cfg.lr}, wd={self.cfg.weight_decay}) | "
                  f"调度器: {self.cfg.scheduler} | 增强: {'开' if self.cfg.use_aug else '关'}")
            print("-" * 78)

        for epoch in range(1, self.cfg.epochs + 1):
            train_loss, train_acc, epoch_time = self.train_one_epoch(epoch)
            val_loss, val_acc, _, _ = self.evaluate(self.val_loader)

            current_lr = self.optimizer.param_groups[0]["lr"]
            is_best = val_acc > self.best_val_acc
            if is_best:
                self.best_val_acc = val_acc
                self.best_epoch = epoch
                self.best_state = {k: v.detach().cpu().clone()
                                   for k, v in self.model.state_dict().items()}
                torch.save(self.best_state, self.ckpt_path)
                self.early_stop_counter = 0
            else:
                self.early_stop_counter += 1

            self.history.append(EpochRecord(
                epoch=epoch, train_loss=train_loss, train_acc=train_acc,
                val_loss=val_loss, val_acc=val_acc, lr=current_lr,
                epoch_time=epoch_time, is_best=is_best,
            ))
            # 每个 epoch 落盘进度文件，供 status.py 实时查看（不影响训练本身）
            self._write_progress(epoch)

            if verbose:
                flag = " <- best" if is_best else ""
                print(f"Epoch {epoch:3d}/{self.cfg.epochs} | "
                      f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
                      f"val loss {val_loss:.4f} acc {val_acc:.4f} | "
                      f"lr {current_lr:.5f} | {epoch_time:.1f}s{flag}")

            # 学习率调度（OneCycleLR 需按 step 调用，其余按 epoch 调用）
            if self.scheduler is not None:
                if self.cfg.scheduler.lower() == "onecycle":
                    self.scheduler.step()
                else:
                    self.scheduler.step()

            # 早停判定
            if self.cfg.early_stop_patience > 0 and self.early_stop_counter >= self.cfg.early_stop_patience:
                if verbose:
                    print(f"早停触发：验证集准确率连续 {self.cfg.early_stop_patience} 个 epoch 未提升，"
                          f"在 epoch {epoch} 停止训练。")
                break

        # 载入最佳权重用于最终评估
        if self.best_state is not None:
            self.model.load_state_dict(self.best_state)

        if verbose:
            print("-" * 78)
            print(f"训练完成。最佳验证准确率 {self.best_val_acc:.4f}（epoch {self.best_epoch}）")
        self.save_history()
        return self.history

    # ------------------------------------------------------------------ #
    # 日志与产物
    # ------------------------------------------------------------------ #
    def _write_progress(self, current_epoch: int) -> None:
        """写入实时进度文件，供 status.py 查看训练进度。

        每个 epoch 结束后调用一次，文件很小，写入开销可忽略。
        后台训练的 stdout 可能被缓冲看不到，这个文件是可靠的进度来源。
        """
        import datetime

        last = self.history[-1] if self.history else None
        payload = {
            "exp_name": self.cfg.exp_name,
            "model": self.cfg.model,
            "epoch": current_epoch,
            "total_epochs": self.cfg.epochs,
            "best_val_acc": self.best_val_acc,
            "best_epoch": self.best_epoch,
            "updated_at": datetime.datetime.now().strftime("%H:%M:%S"),
            "last_epoch": asdict(last) if last is not None else None,
        }
        try:
            with open(os.path.join(self.out_dir, "progress.json"), "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, ensure_ascii=False)
        except OSError:
            pass  # 进度文件写失败不应中断训练

    def save_history(self) -> None:
        """把配置与训练历史写成 JSON（报告数据可追溯）。"""
        payload = {
            "config": asdict(self.cfg),
            "num_params": count_parameters(self.model),
            "best_val_acc": self.best_val_acc,
            "best_epoch": self.best_epoch,
            "history": [asdict(h) for h in self.history],
        }
        with open(os.path.join(self.out_dir, "history.json"), "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    def evaluate_test(self) -> dict:
        """在测试集上评估最终模型，返回指标字典（并保存预测明细）。"""
        assert self.test_loader is not None, "评估测试集需要提供 test_loader"
        test_loss, test_acc, preds, targets = self.evaluate(self.test_loader)
        result = {
            "test_loss": test_loss,
            "test_acc": test_acc,
            "best_val_acc": self.best_val_acc,
            "best_epoch": self.best_epoch,
            "num_params": count_parameters(self.model),
        }
        np_preds = preds.numpy()
        np_targets = targets.numpy()
        np.savez(os.path.join(self.out_dir, "test_predictions.npz"),
                 preds=np_preds, targets=np_targets)
        with open(os.path.join(self.out_dir, "test_metrics.json"), "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        return result
