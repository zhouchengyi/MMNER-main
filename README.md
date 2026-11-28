# MMNER — 多模态命名实体识别（Multimodal NER）

基于 **BERT + ResNet152 + 跨模态 Cross-Attention + CRF** 的多模态命名实体识别模型，在 Twitter2015 数据集上完成文本-图像联合实体识别（PER / LOC / ORG / OTHER）。

## 模型结构

| 模块 | 实现 |
|---|---|
| 文本编码器 | `bert-base-uncased`（768 维） |
| 视觉编码器 | `resnet152`（ImageNet 预训练，2048 维 → 512 维投影） |
| 跨模态融合 | 文本/图像双向 Cross-Attention + 多头自注意力（默认 6 层，8 头） |
| 序列解码 | CRF 层（`pytorch-crf`），BIO 标注 |
| 分类头 | `Linear(768 + 512 → num_tags)` |

标签体系见 `config.py`：`PAD / B-PER / I-PER / B-LOC / I-LOC / B-ORG / I-ORG / B-OTHER / I-OTHER / O / X / CLS / SEP`。

## 目录结构

```
MMNER-main/
├── main.py              # 单卡训练/测试入口
├── ddp_mmner.py         # 分布式（DDP）训练版本
├── config.py            # 全局配置：max_len / max_node / 标签映射
├── metric.py            # 序列标注评测（按 chunk 计算 P/R/F1）
├── model/
│   └── utils.py         # MultiHeadedAttention、PositionwiseFeedForward、SublayerConnection 等
├── utils/
│   ├── CrossAttention.py
│   ├── DisCrossAttention.py
│   └── logger.py
├── my_data/twitter2015/ # 预处理后的样本（train / valid / test）
└── data/twitter2015/    # 原始标注文件（train/valid/test.txt）
```

## 数据格式

`my_data/twitter2015/{train,valid,test}/` 下每个样本由三个文件组成，以样本 id 命名：

| 文件 | 内容 | 示例 |
|---|---|---|
| `0_s.txt` | 以 `\t` 分隔的 token 序列 | `RT	@JayKenMinaj	_	:	Me	outside	...` |
| `0_l.txt` | 与 token 一一对应的 BIO 标签 | `O	O	O	O	O	...	B-PER	I-PER	...` |
| `0_p.txt` | 对应图片 id（用于索引 `image/` 下的图像） | `1015799` |

## 环境依赖

```bash
pip install torch torchvision transformers pytorch-crf numpy tqdm pillow
```

Python 3.8+，训练建议单卡显存 ≥ 16 GB（默认 `train_batch_size=16`、`max_len=128`）。

## 缺失资源说明（重要）

为保证仓库体积，以下**大文件未纳入版本管理**，需自行准备后放回对应路径：

| 资源 | 大小 | 放置路径 | 获取方式 |
|---|---|---|---|
| BERT 权重 | 421 MB | `bert-base-uncased/` | `huggingface-cli download bert-base-uncased --local-dir ./bert-base-uncased` |
| 数据集图片 | 1.2 GB（约 8,300 张） | `data/twitter2015/image/` | 见下方说明 |
| 模型检查点 | 805 MB | `models/model_dis_att_ori1.pt` | 训练产出，或联系作者 |

数据集图片可从 Twitter2015 多模态 NER 公开数据源获取（如 [MNER](https://github.com/jefferyYu/UMT) 等仓库提供的 twitter2015 图像集），解压后按 `id.jpg` 命名放入 `data/twitter2015/image/`。

另需注意：`main.py` 中 `model_path` 为作者原始 Linux 绝对路径，运行前请改为本地的 `./bert-base-uncased`。

## 训练

```bash
python main.py \
  --do_train \
  --txtdir=./my_data/twitter2015 \
  --imgdir=./data/twitter2015/image \
  --ckpt_path=./models/model_dis_att_ori1.pt \
  --num_train_epoch=30 \
  --train_batch_size=16 \
  --lr=0.0001 \
  --seed=2019
```

分布式多卡训练：

```bash
python -m torch.distributed.launch --nproc_per_node=2 ddp_mmner.py --do_train
```

## 测试

```bash
python main.py --do_test --txtdir=./my_data/twitter2015 --imgdir=./data/twitter2015/image
```

预测结果写入 `output/twitter2015/`，评测通过 `metric.evaluate_pred_file` 按实体类别输出精确率 / 召回率 / F1；训练日志位于 `log/`。

## 参数说明

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--txtdir` | `./my_data/twitter2015/` | 预处理文本目录 |
| `--imgdir` | `./data/twitter2015/image/` | 图像目录 |
| `--ckpt_path` | `./models/model_dis_att_ori1.pt` | 检查点保存/加载路径 |
| `--num_train_epoch` | 30 | 训练轮数 |
| `--train_batch_size` | 16 | 批大小 |
| `--lr` | 1e-4 | 学习率 |
| `--seed` | 2019 | 随机种子 |

## 致谢

模型与数据处理流程参考多模态 NER 相关公开工作，代码基于作者（Swift, 2025）实现修改。
