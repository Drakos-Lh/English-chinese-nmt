# English–Chinese Neural Machine Translation (PyTorch)

> **Status: v0.1.0 — Data pipeline and RNN Seq2Seq architecture implemented and tested. Training and evaluation are not yet completed.**  
> **当前进度：v0.1.0 — 数据处理流程与 RNN Seq2Seq 网络结构已实现并通过模块测试；尚未开展正式训练与效果评估。**

A course project for English-to-Chinese neural machine translation (NMT). The current implementation uses a **GRU encoder–decoder with Bahdanau additive attention**, built from individual, independently testable PyTorch modules. The repository is intended to grow into a comparison of RNN-based NMT and a lightweight Transformer.

这是一个英译中神经机器翻译课程项目。目前已实现基于 **GRU + Bahdanau Attention** 的编码器–解码器模型，采用逐模块构建、逐模块验证的开发方式；后续计划加入训练评估和轻量 Transformer 对比。

## 1. Project status / 项目进度

| Component / 模块 | Status / 状态 |
|---|---|
| Dataset inspection, preprocessing, and reproducible splits / 数据处理与划分 | ✅ Implemented and tested |
| English word-level and Chinese character-level tokenizers / 分词与词表 | ✅ Implemented and tested |
| PyTorch Dataset, DataLoader, padding and masks / 批量数据加载 | ✅ Implemented and tested |
| GRU Encoder / 编码器 | ✅ CPU / CUDA tests passed |
| Bahdanau Attention / 注意力机制 | ✅ CPU / CUDA tests passed |
| GRU Decoder / 解码器 | ✅ Implemented; module test available |
| Full Seq2Seq forward pass, teacher forcing and greedy decoding / 完整前向推理 | ✅ Forward/gradient tests passed |
| Model training, checkpoints and loss curves / 正式训练 | ⏳ Planned |
| Translation metrics and attention visualization / 翻译评估与可视化 | ⏳ Planned |
| Minimal Transformer baseline / 轻量 Transformer | ⏳ Planned |

**Note:** Passing structural and gradient checks does *not* mean the model can translate accurately: its parameters have not yet been trained. / **注意：**通过形状和梯度检查不代表具备实际翻译能力；模型尚未训练。

## 2. Repository layout / 目录结构

```text
english-chinese-nmt/
├── data/
│   ├── raw/                 # Downloaded corpus (not tracked)
│   └── processed/           # Generated splits/vocabularies (not tracked)
├── src/
│   ├── data/
│   │   ├── prepare_data.py
│   │   ├── tokenizer.py
│   │   ├── dataset.py
│   │   └── dataloader.py
│   └── rnn/
│       ├── encoder.py
│       ├── attention.py
│       ├── decoder.py
│       └── seq2seq.py
├── runs/                    # Future checkpoints and logs (not tracked)
├── requirements.txt
├── .gitignore
└── README.md
```

The tree shows the core project structure; empty folders and future modules may not appear in Git. / 以上为项目核心目录示意，Git 不追踪空文件夹，未来模块将逐步添加。

## 3. Dataset and preprocessing / 数据集与预处理

- **Source / 数据来源:** [ManyThings / Tatoeba English–Chinese sentence pairs (`cmn-eng.zip`)](https://www.manythings.org/anki/). The downloaded corpus contains English, Chinese and attribution fields; only the first two fields are used as translation pairs. Respect the attribution/license information included with the source data.
- **Corpus size / 原始规模:** 32,028 sentence pairs.
- **Split / 划分:** random, row-level split using `seed=42`: 28,825 in the outer 90% training partition and 3,203 in the 10% test partition. The outer training partition is further split into **25,942 train** + **2,883 validation** examples.
- **Normalization / 规范化:** Unicode NFKC; lowercase English; Traditional-to-Simplified Chinese conversion via OpenCC.
- **Tokenization / 切分:** English regex-based words and punctuation; Chinese Unicode characters.
- **Vocabulary / 词表:** built on the 25,942 actual training examples only; `EN=6,948`, `ZH=2,789` with `<PAD>=0`, `<SOS>=1`, `<EOS>=2`, `<UNK>=3`.
- **Known limitation / 已知限制:** row-level random splitting can place identical source sentences in different splits. The assignment-matching split is retained for this version; leakage/group-split analysis is deferred to later work.

Generated `data/` files are intentionally excluded from Git. Recreate them locally using the command below. / 数据文件不提交至 GitHub，请按下方命令在本地生成。

## 4. Setup / 环境准备

Recommended environment: Python 3.11 and a CUDA-capable PyTorch installation if GPU acceleration is desired. On the development machine, the modules were checked with **PyTorch 2.6.0 + CUDA 12.4** (NVIDIA RTX 3050 Laptop GPU). Other compatible installations may also work.

推荐 Python 3.11；若使用 NVIDIA GPU，请按照显卡驱动兼容性安装 PyTorch。本项目开发环境使用 PyTorch 2.6.0 + CUDA 12.4。

```bash
conda create -n deeplearning python=3.11 -y
conda activate deeplearning

# Example: CUDA 12.4 PyTorch build; choose another build if your driver requires it.
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install opencc-python-reimplemented
```

Other dependencies can be installed from `requirements.txt` **if populated for your local environment**. Avoid assuming that a currently empty file installs the complete environment. / 若本地 `requirements.txt` 已填写依赖，可按需安装；若文件尚为空，则以上命令是目前已知必要的核心安装步骤。

## 5. Reproduce preprocessing / 复现数据预处理

Download `cmn-eng.zip` from [ManyThings](https://www.manythings.org/anki/) and place it at `data/raw/cmn-eng.zip`. From the **repository root**, run:

```bash
python src/data/prepare_data.py \
  --input data/raw/cmn-eng.zip \
  --output-dir data/processed \
  --seed 42 \
  --chinese-conversion t2s
```

Expected generated files / 主要输出：

```text
data/processed/
├── train_full_90.jsonl
├── train.jsonl
├── val.jsonl
├── test.jsonl
├── vocab_en.json
├── vocab_zh.json
├── config.json
└── stats.json
```

## 6. Module tests / 模块验证

Run all commands from the repository root. They are **sanity checks only**, not training scripts. / 以下命令用于独立检查数据、张量维度及梯度，不执行正式训练。

```bash
# Data pipeline
python src/data/tokenizer.py --data-dir data/processed
python src/data/dataset.py --data-dir data/processed
python src/data/dataloader.py --data-dir data/processed --batch-size 32 --seed 42

# Model components (choose cpu or cuda)
python src/rnn/encoder.py --data-dir data/processed --batch-size 32 --device cuda
python src/rnn/attention.py --device cuda
python src/rnn/decoder.py --device cuda

# Full model forward + gradient sanity check
python src/rnn/seq2seq.py --data-dir data/processed --batch-size 32 --device cuda
```

If CUDA is unavailable, replace `--device cuda` with `--device cpu`. Successful checks print `PASS`. / 若没有可用 GPU，请改为 `--device cpu`；通过检查时会打印 `PASS`。

### Tensor conventions / 张量约定

| Tensor | Shape | Description |
|---|---|---|
| `src` | `[B, S]` | Padded English token IDs |
| `tgt` | `[B, T]` | Padded Chinese token IDs |
| `src_mask` | `[B, S]` | `True` = valid token; `False` = padding |
| `encoder_outputs` | `[B, S, 256]` | Encoder states for attention |
| `encoder_hidden` | `[1, B, 256]` | Final encoder GRU state |
| Decoder logits | `[B, 2789]` | One-step next-token scores |
| Seq2Seq logits | `[B, T-1, 2789]` | Teacher-forced next-token scores |

The first target token is `<SOS>` and is not a prediction target. When training is implemented, the next-token loss will compare logits to `tgt[:, 1:]` while ignoring `<PAD>`. / 训练时目标序列右移一位，以 `tgt[:, 1:]` 作为监督标签，并忽略 `<PAD>`。

## 7. Next steps / 后续计划

1. Implement a reproducible RNN training/validation loop, gradient clipping, checkpoints, early stopping and loss curves. / 实现完整训练及验证流程。
2. Evaluate translation examples and visualize attention maps. / 翻译结果评价与 Attention 可视化。
3. Implement and compare a lightweight Transformer on the same data splits. / 实现轻量 Transformer 并进行对比。
4. After the assignment, optionally investigate split overlap and pretrained-LLM fine-tuning. / 作业完成后再探索数据重叠与 LLM 微调。

## 8. Versioning / 版本管理

- **v0.1.0** — Data preparation, batching, GRU Encoder, Bahdanau Attention, GRU Decoder, Seq2Seq integration, and module-level checks.
- Training results and model-quality claims will be added only after the corresponding experiments are run.

---

**Current scope:** an implemented and sanity-tested NMT architecture, **not yet a trained translation system**.  
**当前范围：**已实现并完成基础验证的神经机器翻译架构，**尚未训练为可用的翻译系统**。
