<div align="center">

<img src="assets/sentiment-wave.svg" width="100%" alt="Animated neural network sentiment wave" />

# 🎬 Sentiment Analysis with LSTM

<a href="https://git.io/typing-svg">
  <img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=600&size=22&duration=2800&pause=900&color=8B5CF6&center=true&vCenter=true&width=720&lines=50%2C000+IMDB+reviews+%E2%80%A2+3+neural+models;From+bag-of-words+to+bidirectional+context;Train+%E2%86%92+Compare+%E2%86%92+Visualize+%E2%86%92+Understand" alt="Typing animation describing the project" />
</a>

<p>
  <img src="https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.9+" />
  <img src="https://img.shields.io/badge/TensorFlow-Keras-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow Keras" />
  <img src="https://img.shields.io/badge/Dataset-IMDB-F5C518?style=for-the-badge&logo=imdb&logoColor=black" alt="IMDB dataset" />
  <img src="https://img.shields.io/badge/Notebook-Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white" alt="Jupyter Notebook" />
  <img src="https://img.shields.io/badge/License-All_Rights_Reserved-E11D48?style=for-the-badge" alt="All Rights Reserved" />
</p>

<p>
  A reproducible deep-learning experiment that compares a strong bag-of-words baseline<br />
  with unidirectional and bidirectional LSTMs for binary movie-review classification.
</p>

<a href="sentiment_lstm-jupitar.ipynb"><strong>Explore the notebook →</strong></a>

</div>

---

## ✨ What makes this experiment useful?

This is more than a single-model demo. It builds three classifiers on the same balanced test set, checks the preprocessing pipeline, compares four evaluation metrics, visualizes learned embeddings, and inspects confident mistakes.

| | Experiment highlight |
|:--:|:--|
| 🧪 | **Fair comparison** — MLP, LSTM, and BiLSTM share the same 25K/25K IMDB split |
| ✅ | **Built-in validation** — assertions catch padding, shape, index, and output errors |
| 📊 | **Full evaluation** — accuracy, precision, recall, F1, report, and confusion matrix |
| 🧭 | **Embedding exploration** — PCA and t-SNE projections of learned word vectors |
| 🔍 | **Failure analysis** — surfaces false positives and false negatives by confidence |
| 🎲 | **Reproducible runs** — NumPy and TensorFlow use a fixed seed of `42` |

## 🧠 Experiment pipeline

```mermaid
flowchart LR
    A["🎞️ 50K IMDB Reviews"] --> B["🔢 Top 10K Tokens"]
    B --> C1["Multi-hot Vectors"]
    B --> C2["200-token Sequences"]
    C1 --> D1["MLP Baseline"]
    C2 --> D2["64-unit LSTM"]
    C2 --> D3["64-unit BiLSTM"]
    D1 --> E["📊 Evaluation"]
    D2 --> E
    D3 --> E
    E --> F["🔍 Error Analysis"]
    E --> G["🗺️ PCA + t-SNE"]

    classDef data fill:#172554,stroke:#60a5fa,color:#fff;
    classDef model fill:#3b0764,stroke:#c084fc,color:#fff;
    classDef result fill:#052e16,stroke:#4ade80,color:#fff;
    class A,B,C1,C2 data;
    class D1,D2,D3 model;
    class E,F,G result;
```

## 🏆 Results

Results below come from the saved notebook run on the held-out **25,000-review test set**.

| Model | Accuracy | Precision | Recall | F1 |
|:--|--:|--:|--:|--:|
| **🥇 Baseline MLP (BoW)** | **88.36%** | **89.82%** | 86.54% | **88.15%** |
| 🥈 Bidirectional LSTM | 84.76% | 83.50% | **86.66%** | 85.05% |
| 🥉 Unidirectional LSTM | 83.41% | 83.13% | 83.83% | 83.48% |

> [!NOTE]
> The simpler BoW baseline wins this run. Frequent sentiment-bearing words are highly predictive in IMDB reviews, while the recurrent models are more expensive and more sensitive to training choices. The BiLSTM still improves over the one-way LSTM and achieves the best positive-class recall.

## 🏗️ Model designs

<table>
  <tr>
    <th width="33%">MLP · Bag of Words</th>
    <th width="33%">Unidirectional LSTM</th>
    <th width="33%">Bidirectional LSTM</th>
  </tr>
  <tr>
    <td><code>10,000-d multi-hot</code><br />↓<br /><code>Dense(64) + Dropout</code><br />↓<br /><code>Dense(32) + Dropout</code><br />↓<br /><code>Sigmoid</code></td>
    <td><code>Embedding(10K, 64)</code><br />↓<br /><code>LSTM(64)</code><br />↓<br /><code>Dense(32) + Dropout</code><br />↓<br /><code>Sigmoid</code></td>
    <td><code>Embedding(10K, 64)</code><br />↓<br /><code>Bidirectional LSTM(64)</code><br />↓<br /><code>Dense(32) + Dropout</code><br />↓<br /><code>Sigmoid</code></td>
  </tr>
  <tr>
    <td align="center"><strong>642,177 params</strong></td>
    <td align="center"><strong>675,137 params</strong></td>
    <td align="center"><strong>710,209 params</strong></td>
  </tr>
</table>

## 🚀 Quick start

### 1. Get the project

```bash
git clone https://github.com/SamaunRezvi/sentiment-analysis-lstm-imdb.git
cd sentiment-analysis-lstm-imdb
```

### 2. Create an environment and install dependencies

```bash
python -m venv .venv
```

<details>
<summary><strong>Activate the environment</strong></summary>

**Windows (PowerShell)**

```powershell
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
source .venv/bin/activate
```

</details>

```bash
python -m pip install --upgrade pip
pip install tensorflow numpy scikit-learn matplotlib seaborn jupyter
```

### 3. Launch the experiment

```bash
jupyter notebook sentiment_lstm-jupitar.ipynb
```

Run all cells from top to bottom. The IMDB dataset downloads automatically on the first run.

> [!TIP]
> For much faster LSTM training, upload the notebook to Google Colab and select **Runtime → Change runtime type → T4 GPU**.

## 📓 Notebook roadmap

```text
01  Load and inspect the IMDB dataset
02  Pad sequences and build bag-of-words vectors
03  Validate the data pipeline with sanity checks
04  Train the MLP baseline
05  Train the unidirectional LSTM
06  Train the bidirectional LSTM
07  Compare accuracy, precision, recall, and F1
08  Visualize embeddings with PCA and t-SNE
09  Generate a classification report and confusion matrix
10  Analyze high-confidence failure cases
```

Running the visualization cells generates:

```text
model_comparison.png   embeddings_pca.png
embeddings_tsne.png    confusion_matrix.png
```

## 🔬 Key configuration

| Setting | Value |
|:--|:--|
| Dataset | Keras IMDB movie reviews |
| Train / test samples | 25,000 / 25,000 |
| Classes | Negative / Positive |
| Vocabulary | 10,000 most frequent tokens |
| Sequence length | 200 tokens |
| Embedding dimension | 64 |
| LSTM units | 64 |
| Optimizer | Adam |
| Loss | Binary cross-entropy |
| Random seed | 42 |

## 🧩 What the models struggle with

- Sarcasm and irony where positive words express a negative opinion
- Mixed reviews that praise one aspect while criticizing another
- Long-range negation such as “not as bad as I expected”
- Reviews whose decisive context appears after the 200-token cutoff
- Rare words mapped outside the 10,000-token vocabulary

## 🛠️ Tech stack

`Python` · `TensorFlow / Keras` · `NumPy` · `scikit-learn` · `Matplotlib` · `Seaborn` · `Jupyter`

## 📜 License and academic use

**Copyright © 2026 Samaun Rezvi. All rights reserved.**

This repository contains an academic assignment and research work. No part of the notebook, source code, analysis, figures, or documentation may be copied, reproduced, modified, redistributed, published, or submitted—partially or entirely—without prior written permission from the copyright holder.

Viewing this repository for personal reference is permitted. Any academic citation or authorized use must clearly credit **Samaun Rezvi**. See the [LICENSE](LICENSE) file for the complete terms.

---

<div align="center">
  <sub>Built for learning, comparing, and understanding sequence models—not just reporting one accuracy score.</sub>
  <br /><br />
  <sub>© 2026 Samaun Rezvi · All Rights Reserved</sub>
  <br /><br />
  <a href="#-sentiment-analysis-with-lstm">⬆ Back to top</a>
</div>
