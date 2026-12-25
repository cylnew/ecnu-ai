# 实验四 · Multi30k 德译英

所有命令从本文件所在目录执行。使用 Python 3.13、PyTorch 2.6.0、CUDA 12.4。推荐支持 BF16 的 NVIDIA GPU，CPU 也能运行。初次运行需要连接 Hugging Face，下载数据及约 1.6 GB 的评估模型。

## 复现

```powershell
python -m pip install -r requirements.txt
python code/download.py
python code/train.py
python code/evaluate.py
python code/plot.py
```

1. 下载 bentrevett/multi30k 的 train、val、test 文件并检查样本数。仅用训练集构建词表，不合并数据。
2. 分别训练三层 GRU 和两层 Transformer。两种结构各试两档峰值学习率，种子 42，每组最多 15 轮。每次运行覆盖同名的训练日志和权重。不同硬件、GPU 算法和负载可能导致分数和耗时变化。
3. 按验证集逐词交叉熵最低的轮次和学习率选权重。两种模型均贪心解码，最多生成 50 个词元。只在选定模型后使用 1000 条测试样本。英文转小写，预测词元用 Treebank 规则还原为句子。
4. 评估使用 SacreBLEU 的语料级累积 BLEU（1、2、4 阶，0–100）、rouge-score 的逐句 ROUGE-L F1 均值和 bert-score 的平均 F1（0–1）。使用 microsoft/deberta-large-mnli，lang=en，默认参数。可选离线方式为把该仓库的 config.json、vocab.json、merges.txt、tokenizer_config.json 和 pytorch_model.bin 放在 data/deberta/，脚本从 bert-score 默认映射读取层号。

## 输出

- results/*.csv 记录各轮损失、训练和验证秒数与参数量。训练时间包括组批、前向、反向与参数更新，排除验证和存盘。
- results/*.pt 是验证集最优权重。results/metrics.json 给出选模和测试指标，translations.jsonl 逐句保存原文、参考、译文及 ROUGE-L。
- results/curves.png 是训练与验证曲线。压缩包不含数据、权重或本机依赖。

## 加分实验

在完成基础部分的训练和评估后运行：

```powershell
python code/attention_experiment.py --train
```

已有注意力模型权重时，去掉 `--train` 即可重新评估和绘图。该实验沿用三层 GRU 的训练设置和入选学习率 0.003。解码器通过 64 维 Bahdanau 加性注意力访问编码器的逐词输出，填充位置在 softmax 前屏蔽。两张图固定选取测试集前两条，横轴是德语源词元，纵轴是贪心生成的英语词元。颜色表示生成该词元时的注意力权重，每行和为 1。

指标和译文分别保存到 `results/attention-metrics.json` 和 `results/attention-translations.jsonl`。图像和原始矩阵以 `attention-example-` 开头。

## 其余加分实验

在已有基础模型、测试译文和评估依赖的环境中运行：

```powershell
python code/manual_transformer.py
python -c "import sys; sys.path.insert(0,'code'); from train import data,train,Seq; v,s=data(); train('gru-grad',.003,v,s,model_class=lambda sizes:Seq('gru3',sizes),record_grad=True)"
python code/extra_experiments.py
python code/extra_visuals.py
```

手写 Transformer 使用独立 Q/K/V 投影和 PyTorch 的缩放点积注意力算子，两种变体只改变块内归一化位置。两组均以峰值学习率 0.001 训练 15 轮以内。Beam Search 使用基础 Transformer 的最优权重，按验证 BLEU-4 在宽度 1、2、4 中选宽度，长度惩罚指数固定为 0.6。统一测试结果见 results/extra-metrics.json。梯度图记录全模型范数在裁剪前的每轮均值和触发裁剪的批次百分比。generation-trace.json 保存首个测试样例每步的前缀和三个最高概率候选，概率在屏蔽 PAD、BOS 后归一化。

层归一化位置的对照参考 Xiong 等（ICML 2020），https://proceedings.mlr.press/v119/xiong20b.html 。束搜索的长度归一化参考 Wu 等（2016），https://arxiv.org/abs/1609.08144 。

`python code/check_masks.py` 可独立检查手写模型的填充掩码与因果掩码。可视化脚本另存 results/gradients.png 和 results/generation-trace.png。
