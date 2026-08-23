# Multi-label Toxic Comment Detection

### Supervised Classification and Unsupervised Clustering

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-DistilBERT-red?logo=pytorch&logoColor=white)
![Status](https://img.shields.io/badge/status-completed-brightgreen)
![License](https://img.shields.io/badge/license-academic-lightgrey)

**Text Mining and Search** · Università degli Studi di Milano-Bicocca · A.Y. 2025–2026

A dual-strategy NLP system for detecting toxic content in the Jigsaw Toxic Comment dataset — combining **supervised multi-label classification** (for real-time, precise detection) with **unsupervised clustering** (for discovering hidden or emerging toxic subcultures).

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Key Findings](#key-findings)
- [Repository Contents](#repository-contents)
- [Tech Stack](#tech-stack)
- [Authors](#authors)
- [References](#references)

---

## Overview

Manual moderation cannot keep up with the scale of online discourse, and traditional keyword filters miss context-dependent toxicity (sarcasm, coded language, implicit hate). This project evaluates three computational paradigms — **statistical**, **deep learning**, and **transformer-based** — for multi-label toxicity classification, and pairs them with **semantic clustering** to surface toxic patterns that predefined labels miss entirely.

| Goal | Approach |
|---|---|
| **Precise, real-time detection** | Multi-label classification across 6 toxicity categories |
| **The "Contextual Premium"** | Quantify how much dynamic (Transformer) embeddings improve over static ones |
| **Emerging pattern discovery** | Unsupervised clustering to uncover toxic microcommunities without labels |

---

## Dataset

| | |
|---|---|
| **Source** | [Jigsaw Toxic Comment Classification Challenge](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge) (Kaggle, Wikipedia talk-page edits) |
| **Training set** | 159,571 comments |
| **Test set** | 153,164 comments → 63,978 valid after removing unscored (-1) entries |
| **Labels** | 6 binary toxicity categories: `toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate` (multi-label — a comment can carry several at once) |
| **Key challenge** | Severe class imbalance — `threat` (0.29%) and `identity_hate` (0.88%) each make up under 1% of the data |

Two separate preprocessing pipelines were used: an aggressive TF-IDF pipeline (lemmatization, stop-word removal, ~3.68% data loss) and a minimal-intervention neural pipeline that preserves stop-words and sentence structure for embedding models (~0.15% data loss).

---

## Methodology

**Text Representation** — four paradigms compared side by side:

| Model | Type | Dimensions | Strength |
|---|---|---|---|
| TF-IDF | Sparse, N-grams (1,2) | 100,000 | Speed, interpretability, exact keyword capture |
| FastText | Static embeddings | 300 | Robust to OOV terms, slang, misspellings |
| DistilBERT | Contextual (Transformer) | 768 | Resolves polysemy via self-attention |
| SBERT (`all-MiniLM-L6-v2`) | Contextual, sentence-level | 384 | Semantic similarity, built for clustering |

**Classification**
- **Statistical baselines:** Ridge Classifier & LinearSVC on TF-IDF (One-vs-Rest, `class_weight='balanced'`)
- **Deep learning baseline:** Text CNN (3 parallel conv layers, kernels 3/4/5) on FastText embeddings
- **State-of-the-art:** Fine-tuned DistilBERT ([CLS]-token classification)
- **Class imbalance handling:** Focal Loss (Text CNN: γ=2, DistilBERT: γ=3) + per-label threshold optimization (step size 0.01)

**Clustering**
- **Statistical:** TF-IDF → Truncated SVD (50 components) → K-Means (Elbow method) and HDBSCAN
- **Semantic:** SBERT → UMAP (5D, cosine metric) → K-Means (k=5) and HDBSCAN
- **Cluster profiling:** class-based TF-IDF (c-TF-IDF) keyword extraction + Toxic Purity scoring per cluster

---

## Key Findings

### Classification: the "Contextual Premium"

| Model | Representation | Macro ROC-AUC | Macro F1 |
|---|---|---|---|
| Ridge Classifier | TF-IDF | 0.9553 | 0.4875 |
| LinearSVC | TF-IDF | 0.9692 | 0.5483 |
| Text CNN | FastText | 0.9555 | 0.4764 |
| **DistilBERT** | **Contextual** | **0.9858** | **0.6200** |

- **DistilBERT is the clear winner**, beating the Text CNN baseline by **+30.1% F1** — its self-attention resolves ambiguous words (e.g. "kill the process" vs. "kill you") that static embeddings can't.
- **Surprising result:** the simple statistical baseline (LinearSVC, F1 0.548) *outperformed* the deep learning baseline (Text CNN, F1 0.476). TF-IDF's high-dimensional sparse vectors preserve explicit toxic keywords better than FastText's compressed static vectors — a good statistical model can beat a naive deep learning one.
- DistilBERT achieved standout performance on the hardest minority class, **`identity_hate`** (F1: 0.63), showing contextual embeddings are essential for nuanced hate-speech detection, not just raw accuracy.

### Clustering: uncovering hidden toxic subcultures

| Feature Space | Algorithm | Silhouette Score | Cluster Purity |
|---|---|---|---|
| TF-IDF | K-Means | 0.2328 | 90.48% |
| TF-IDF | HDBSCAN | 0.5826 | 90.56% |
| SBERT | K-Means | 0.2783 | 89.42% |
| **SBERT** | **HDBSCAN** | **0.5177** | **94.15%** |

- **SBERT + UMAP + HDBSCAN is the best unsupervised strategy** — it identified **174 semantic micro-clusters** (vs. only 4–5 broad clusters from K-Means), isolating high-purity toxic subcultures invisible to keyword-based methods:

  | Cluster | Purity | Specialization |
  |---|---|---|
  | Targeted LGBTQ+ harassment | 97.81% | |
  | Gender-based attacks | 90.77% | |
  | Sexual orientation harassment | 86.55% | |

- K-Means on raw TF-IDF mostly separates *topics* (e.g. "Wikipedia editing") rather than *toxicity* — its largest cluster (134K comments) has just 1.12% toxic purity. Semantic, density-based clustering is what actually finds the abuse.

### Bottom line

A **hybrid deployment** is recommended: **DistilBERT** for real-time, high-precision filtering of known toxicity types, complemented by periodic **SBERT + HDBSCAN clustering** to proactively detect emerging, uncatalogued abuse patterns.

---

## Repository Contents

| File | Description |
|---|---|
| `Text_Classification_Clustering_TF-IDF.ipynb` | Statistical baseline — Ridge, LinearSVC, K-Means, HDBSCAN on TF-IDF |
| `Text_Classification_FastText_DistillBERT.ipynb` | Deep learning (Text CNN) & fine-tuned DistilBERT classification |
| `Text_Clustering_SBERT.ipynb` | Semantic clustering — SBERT + UMAP + K-Means / HDBSCAN |
| `TM&S_Report.pdf` | Full academic report (methodology, results, discussion) |
| `TM&S_Presenatation.pdf` | Summary slide deck |

*Note: the Jigsaw dataset and FastText embeddings (`crawl-300d-2M.vec`) are not included in this repo due to size — see [How to Run](#how-to-run) below.*

---

## How to Run

1. Upload the notebooks to a [Kaggle Notebook](https://www.kaggle.com/).
2. Add the required datasets via **Add Data**: search for *"Jigsaw Toxic Comment Classification Challenge"* and *"fasttext-crawl-300d-2m"*.
3. Enable a GPU accelerator (**Settings → Accelerator → GPU T4 x2**) for the classification and clustering notebooks.
4. Run all cells — each notebook installs its own dependencies (`pip install` commands are included at the top).

---

## Tech Stack

`Python` · `Pandas` · `NumPy` · `SciPy` · `Scikit-learn` · `PyTorch` · `Transformers` (DistilBERT) · `Sentence-Transformers` (SBERT) · `FastText` · `UMAP` · `HDBSCAN` · `NLTK` · `WordCloud` · `Matplotlib` / `Seaborn`

---

## My Contribution

While this was a two-person project, my work centered on the neural and semantic side of the pipeline:

- **Classification** — built the word-embedding-based supervised models: FastText / Text CNN and the fine-tuned DistilBERT
- **Clustering** — led the semantic clustering pipeline (SBERT + UMAP + HDBSCAN)

---

## Authors

**Any Das**, **Aarohi Rakeshkumar Mistry**
CdLM Data Science, Università degli Studi di Milano-Bicocca

---

## References

Dataset: [Jigsaw Toxic Comment Classification Challenge](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge), Kaggle, 2018.

Key models: Sanh et al., *DistilBERT* (2019) · Reimers & Gurevych, *Sentence-BERT* (2019) · Bojanowski et al., *FastText* (2017) · McInnes et al., *UMAP* (2018) · Campello et al., *HDBSCAN* (2013)
