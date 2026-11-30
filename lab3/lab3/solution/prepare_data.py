"""下载 CIFAR-10 并验证数据管道（一次性准备脚本）。"""
import time

from dataset import CIFAR10_CLASSES, LoaderConfig, build_dataloaders

t0 = time.time()
cfg = LoaderConfig(batch_size=128, num_workers=4, seed=42, val_size=5000)
tr, va, te, info = build_dataloaders(cfg, use_aug=True, download=True)

print(f"下载/加载耗时: {time.time() - t0:.1f}s")
print(f"训练 batches: {len(tr)} | 验证 batches: {len(va)} | 测试 batches: {len(te)}")
print(f"训练集 {info['num_train']} | 验证集 {info['num_val']} | 测试集 {info['num_test']}")
print(f"训练集类别分布: {info['train_class_dist']}")
print(f"验证集类别分布: {info['val_class_dist']}")

# 检查一个 batch 的数值范围
xb, yb = next(iter(tr))
print(f"batch shape: {xb.shape} | dtype: {xb.dtype} | 范围: [{xb.min():.3f}, {xb.max():.3f}]")
print(f"标签范围: [{yb.min().item()}, {yb.max().item()}]")
print(f"验证集前 5 个标签: {[CIFAR10_CLASSES[i] for i in yb[:5].tolist()]}")
print("数据管道准备完成。")
