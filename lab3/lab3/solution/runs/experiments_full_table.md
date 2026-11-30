# 对照实验汇总（full）

| 实验名 | 模型 | 说明 | 测试准确率 | 最佳验证准确率 | 参数量 | 训练耗时(min) |
|---|---|---|---|---|---|---|
| E1_baseline | simple_cnn | 基线：SimpleCNN，无 BN、无增强、无调度 | **0.7529** | 0.7614 | 620,362 | 1.5 |
| E2_bn | simple_cnn | E1 + BatchNorm（模型自带 BN，去掉 Dropout） | **0.7688** | 0.7818 | 620,810 | 1.6 |
| E3_bn_aug | simple_cnn | E2 + 数据增强（RandomCrop + HorizontalFlip） | **0.7688** | 0.7818 | 620,810 | 1.6 |
| E4_bn_aug_drop | simple_cnn | E3 + Dropout(0.5) | **0.7905** | 0.7944 | 620,810 | 1.6 |
| E5_full | simple_cnn | E4 + 余弦退火学习率调度（最终基线模型） | **0.8300** | 0.8410 | 620,810 | 1.6 |
| E6_resnet18 | resnet18 | 架构对比：ResNet18 (CIFAR版)，无预训练 | **0.8567** | 0.8640 | 11,173,962 | 11.1 |
| E7_resnet18_se | resnet18_se | 架构对比：ResNet18 + SE 通道注意力（创新） | **0.8489** | 0.8606 | 11,263,042 | 13.4 |
| E8_pretrained | pretrained_resnet18 | 预训练微调：ImageNet ResNet18 迁移到 CIFAR-10 | **0.9438** | 0.9470 | 11,173,962 | 12.0 |
| E9_scheduler_step | simple_cnn | 优化策略对比：MultiStepLR 替代 CosineAnnealingLR | **0.8101** | 0.8200 | 620,810 | 1.5 |
| E10_label_smoothing | simple_cnn | 优化策略对比：Label Smoothing (0.1) 正则化 | **0.8351** | 0.8434 | 620,810 | 1.7 |
| E11_earlystop | simple_cnn | 优化策略对比：早停（patience=5） | **0.8300** | 0.8410 | 620,810 | 1.6 |
| E12_adamw | simple_cnn | 优化策略对比：AdamW + OneCycleLR | **0.7329** | 0.7234 | 620,810 | 1.7 |
| E13_strong_aug | simple_cnn | 增强策略对比：强增强（+ColorJitter + RandomErasing） | **0.8300** | 0.8410 | 620,810 | 1.7 |
| E14_resnet18_strong | resnet18 | 增强策略对比：ResNet18 + 强增强（创新组合） | **0.8614** | 0.8702 | 11,173,962 | 12.7 |
