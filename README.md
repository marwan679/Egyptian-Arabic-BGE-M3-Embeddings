<div align="center">

# 🚀 Egyptian Arabic BGE-M3 Embeddings (567M Backbone Scaling)

### *توسيع نموذج تضمين النصوص المصرية باستخدام BAAI/bge-m3*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/marwan679/Egyptian-Arabic-BGE-M3-Embeddings/blob/main/Direction_2_BGE_M3_Egyptian_Embeddings.ipynb)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Sentence Transformers](https://img.shields.io/badge/Sentence--Transformers-%E2%89%A53.0.0-FF9D00?logo=huggingface&logoColor=white)](https://www.sbert.net/)
[![Base Model](https://img.shields.io/badge/Backbone-BAAI%2Fbge--m3%20(567M)-8A2BE2)](https://huggingface.co/BAAI/bge-m3)
[![Context Length](https://img.shields.io/badge/Context%20Window-Up%20to%208%2C192%20Tokens-blue)](https://huggingface.co/BAAI/bge-m3)
[![Precision](https://img.shields.io/badge/Precision-Native%20BF16%20%7C%20L4%20GPU-76B900?logo=nvidia&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**High-capacity backbone scaling for Modern Colloquial Egyptian Arabic (*عامية مصرية*) by fine-tuning `BAAI/bge-m3` (567M parameters, 1,024 dimensions, up to 8,192-token context) with contrastive learning, gradient accumulation, and native `bfloat16` precision.**

</div>

---

## 📋 Overview

While 110M-parameter BERT encoders excel at short FAQ retrieval, complex enterprise RAG pipelines often require deeper cross-sentence reasoning, higher semantic capacity, and long-context document indexing (legal texts, contracts, banking terms, multi-paragraph service guides).

This project scales the Egyptian Arabic embedding pipeline from BERT-base (110M) to **`BAAI/bge-m3`** (**567M parameters**, XLM-RoBERTa architecture), delivering **1,024-dimensional dense embeddings** and **up to 8,192-token context support**, fine-tuned specifically on colloquial Egyptian queries and hard-negative triplets.

### ✨ Key Highlights

- **5× Parameter Scaling (`BAAI/bge-m3`)**: Upgrades capacity from 110M to 567M parameters for nuanced colloquial & code-switched (Arabic + English terms like `OTP`, `NFC`, `LRT`, `Amazon Prime`) reasoning.
- **1,024-Dim Rich Representations**: Captures fine-grained semantic distinctions across confusingly similar regulatory and financial passages.
- **Long-Context Architecture (Up to 8,192 Tokens)**: Trained with `max_seq_length=512` for rapid FAQ fine-tuning and extendable up to `8192` tokens at inference time for full contracts and policies.
- **L4-Tuned Stability**: Combines `per_device_train_batch_size=32`, `gradient_accumulation_steps=2` (effective batch size `64`), conservative `learning_rate=1e-5`, and native `bf16` mixed precision to prevent catastrophic forgetting and fit comfortably in 24 GB VRAM.
- **Zero-Shot vs. Fine-Tuned Benchmarking**: Benchmarks pre-trained `BAAI/bge-m3` on the validation set before training and measures test-set accuracy gain afterwards.

---

## 🏗️ BGE-M3 Scaling Architecture

```mermaid
flowchart LR
    A["Egyptian Triplets<br/>(Anchor · Positive · Hard Negative)"] --> B["Dialect-Safe Normalization<br/>(Strip Tatweel & Elongation)"]
    B --> C["BAAI/bge-m3 Backbone<br/>(567M XLM-R · Up to 8192 Ctx)"]
    C --> D["Dense CLS / Pooling<br/>(1,024-dim Vector)"]
    D --> E["MultipleNegativesRankingLoss<br/>(scale=20.0 · Grad Accum x2)"]
    E --> F["TripletEvaluator<br/>(Zero-Shot vs Fine-Tuned Gain)"]
    F --> G["Exported Encoder<br/>./egyptian-bge-m3-embeddings"]
```

---

## ⚙️ Model & Training Configuration

| Parameter | Value | Notes |
| :--- | :--- | :--- |
| **Backbone Model** | `BAAI/bge-m3` | 567M params, XLM-RoBERTa multilingual foundation |
| **Embedding Dimension** | `1,024` | Dense normalized vector space |
| **Sequence Length** | `512` (train) · up to `8,192` (cap) | Extendable for full-document RAG |
| **Loss Function** | `MultipleNegativesRankingLoss` | `scale=20.0` with in-batch + hard negatives |
| **Micro Batch / Grad Accum** | `32` × `2` = **`64` effective** | VRAM-friendly contrastive batching on L4 (24 GB) |
| **Epochs & LR** | `3` epochs · `1e-5` LR | Lower LR preserves multilingual & long-context priors |
| **Regularization** | `warmup_ratio=0.1`, `weight_decay=0.01` | Smooth optimization on 567M parameters |
| **Precision** | `bf16=True` (auto-detected) | Critical for 567M numerical stability |
| **Eval Strategy** | Dynamic `steps` | `250` (≥70k), `150` (≥30k), `50` (<30k) |

---

## 📊 Dataset Tiers & Egyptian Domain Coverage

The notebook auto-detects `data_100k/` → `data_50k/` → `data/` automatically.

| Tier | Folder | Train | Validation | Test | Total Triplets | Est. L4 Train Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Fast Iteration** *(Included)* | `data/` | 8,000 | 1,000 | 1,000 | **10,000** | ~6–8 min |
| **Production** *(Script)* | `data_50k/` | 40,000 | 5,000 | 5,000 | **50,000** | ~18–22 min |
| **Foundation** *(Script)* | `data_100k/` | 80,000 | 10,000 | 10,000 | **100,000** | ~35–42 min |

Covers 10 real-world Egyptian sectors: **Fintech & Banking (17.9%)**, **E-Commerce & Retail (16.5%)**, **Government Services (16.5%)**, **Telecom & Internet (13.7%)**, **Transportation & Commute (9.2%)**, **Healthcare (7.6%)**, **Housing & Real Estate (6.9%)**, **Utilities (6.1%)**, **Automotive (3.5%)**, and **Education (2.1%)**.

---

## 🚀 Quickstart

### Option 1: Run on Google Colab (Recommended — NVIDIA L4 GPU)

1. Click the **Open in Colab** badge at the top of this README.
2. Select **Runtime → Change runtime type → GPU → L4 GPU** (24 GB VRAM recommended for 567M `bge-m3`).
3. Clone the repo inside Colab (and optionally generate the 100K dataset):

```python
!git clone https://github.com/marwan679/Egyptian-Arabic-BGE-M3-Embeddings.git
%cd Egyptian-Arabic-BGE-M3-Embeddings

# Optional: Generate the 100K foundation dataset before training
!python scripts/scale_dataset_100k.py
```

4. Run all cells in `Direction_2_BGE_M3_Egyptian_Embeddings.ipynb`.

### Option 2: Run Locally

```bash
git clone https://github.com/marwan679/Egyptian-Arabic-BGE-M3-Embeddings.git
cd Egyptian-Arabic-BGE-M3-Embeddings

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Optional: generate 50k or 100k dataset tiers
python scripts/scale_dataset_100k.py

jupyter notebook Direction_2_BGE_M3_Egyptian_Embeddings.ipynb
```

---

## 🔍 Colloquial RAG Inference Example

```python
import torch
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("./egyptian-bge-m3-embeddings")
# Optionally extend up to 8192 tokens for long legal/policy documents:
# model.max_seq_length = 4096

knowledge_base = [
    "القطار الكهربائي الخفيف LRT ينطلق من محطة عدلي منصور التبادلية ويمر بمدن العبور والشروق وبدر وصولاً للعاصمة الإدارية والعاشر من رمضان.",
    "البنوك المصرية لا تطلب إطلاقاً كود التحقق السري المؤقت OTP أو أرقام البطاقة السرية هاتفياً؛ وفي حالة الشك اتصل فوراً بالخط الساخن لبنكك لوقف البطاقات."
]

query = "عايز اروح العاصمة الإدارية بالمترو والقطار الكهربائي من عدلي منصور"
corpus_emb = model.encode(knowledge_base, convert_to_tensor=True, normalize_embeddings=True)
query_emb = model.encode(query, convert_to_tensor=True, normalize_embeddings=True)

scores = torch.nn.functional.cosine_similarity(query_emb, corpus_emb)
print(f"Top Match ({scores.max().item():.4f}): {knowledge_base[scores.argmax()]}")
```

---

## 📁 Repository Structure

```text
Egyptian-Arabic-BGE-M3-Embeddings/
├── Direction_2_BGE_M3_Egyptian_Embeddings.ipynb  # BGE-M3 scaling & RAG demo notebook
├── data/                                         # Ready-to-run 10K Egyptian triplets (8k/1k/1k)
│   ├── train.jsonl
│   ├── val.jsonl
│   └── test.jsonl
├── scripts/
│   ├── scale_dataset_10k.py                      # 10K triplet generator
│   ├── scale_dataset_50k.py                      # 50K triplet generator
│   ├── scale_dataset_100k.py                     # 100K triplet generator
│   └── create_direction_notebooks.py             # Notebook builder script
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 🔗 Egyptian Arabic Embedding Model Series

| Project | Backbone | Objective / Technique | Dims | Best For |
| :--- | :--- | :--- | :---: | :--- |
| **[CAMeLBERT-DA + MNRL](https://github.com/marwan679/Egyptian-Arabic-Embedding-CAMeLBERT-MNRL)** | `CAMeLBERT-DA` (110M) | `MultipleNegativesRankingLoss` | `768` | Fast asymmetric retrieval baseline |
| **[Matryoshka + GradCache](https://github.com/marwan679/Egyptian-Arabic-Matryoshka-GradCache-Embeddings)** | `CAMeLBERT-DA` (110M) | `MatryoshkaLoss` + `CachedMNRL` | `768 → 64` | 3x–6x lower vector DB cost & fast search |
| **[BGE-M3 Backbone Scaling](https://github.com/marwan679/Egyptian-Arabic-BGE-M3-Embeddings)** *(This Repo)* | `BAAI/bge-m3` (567M) | `MNRL` + Grad Accum + BF16 | `1,024` | Long documents (8,192 ctx) & complex RAG |

---

## 🙏 Acknowledgments & License

- Fine-tuning workflow inspired by **Chapter 10** of *Hands-On Large Language Models* (Jay Alammar & Maarten Grootendorst).
- Foundation backbone by **Beijing Academy of Artificial Intelligence (BAAI)** (`BAAI/bge-m3`).
- Released under the [MIT License](LICENSE).
