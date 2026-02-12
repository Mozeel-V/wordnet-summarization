# 🧠 WordNet-Based Extractive Text Summarization

An extractive text summarization system that leverages **WordNet's semantic graph** to identify and rank the most salient sentences in a document. Evaluated using ROUGE-1 and ROUGE-2 metrics on the BBC News Summary dataset.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Pipeline](#pipeline)
- [Dataset](#dataset)
- [Implementation Highlights](#implementation-highlights)
- [Installation](#installation)
- [Usage](#usage)
- [Evaluation](#evaluation)
- [Project Structure](#project-structure)
- [Future Scope](#future-scope)

---

## Overview

Traditional extractive summarization methods often rely on surface-level statistics (TF-IDF, word frequency). This project goes deeper by exploiting the **semantic relationships** encoded in Princeton WordNet — hypernymy, hyponymy, meronymy, and more — to build a meaning-aware representation of each document.

The core idea:
1. Map every content word to its WordNet **synsets** (sense groups)
2. Build a **semantic similarity graph** over those synsets
3. Run a **PageRank-style random walk** to find the most central concepts
4. Score sentences by how well they cover important concepts, refined by **PCA-based salience**
5. Select the top-ranked sentences as the summary

---

## Pipeline

```
┌─────────────────────────────────────────────────────────────────┐
│                     INPUT DOCUMENT                              │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│  STEP 1: PREPROCESSING                                          │
│  ├── Sentence segmentation (NLTK sent_tokenize)                 │
│  ├── Tokenization + POS tagging (word_tokenize, pos_tag)        │
│  ├── Bigram collocation detection (PMI scoring, top-30)         │
│  ├── Stopword removal                                           │
│  └── Content word filtering (Nouns, Verbs, Adjectives, Adverbs) │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│  STEP 2: WORDNET SUB-GRAPH CONSTRUCTION                         │
│  ├── Map POS tags → WordNet POS (Treebank → WN)                 │
│  ├── Retrieve top-3 synsets per content token                   │
│  ├── Build synset inventory (unique synsets across document)    │
│  └── Construct similarity graph:                                │
│       edge weight = 0.6 × Wu-Palmer + 0.4 × Path Similarity     │
│       threshold = 0.2 (prune weak edges)                        │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│  STEP 3: SYNSET RANKING (Random Walk / PageRank)                │
│  ├── Initialize uniform distribution over synsets               │
│  ├── 25 iterations, damping factor d = 0.85                     │
│  ├── Frequency prior injection for stability                    │
│  └── Output: importance score per synset                        │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│  STEP 4: SENTENCE SELECTION                                     │
│  ├── Build sentence × synset matrix (log-transformed weights)   │
│  ├── Compute coverage score per sentence                        │
│  └── Final score = α × coverage + (1-α) × PCA salience          │
│       where α = 0.6                                             │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│  STEP 5: PCA (Principal Component Analysis)                     │
│  ├── Mean-center the sentence-synset matrix                     │
│  ├── Eigendecomposition of covariance matrix (NumPy)            │
│  ├── Project onto top-2 principal components                    │
│  └── Salience = normalized L2 norm of projection                │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│  OUTPUT: Top 25% of sentences, in original document order       │
└─────────────────────────────────────────────────────────────────┘
```

---

## Dataset

**BBC News Summary** — a corpus of 1,000 BBC news articles with human-written reference summaries.

| Category | Articles | Description |
|---|---|---|
| Business | 200 | Financial markets, economy, corporate news |
| Entertainment | 200 | Film, music, TV, celebrity news |
| Politics | 200 | UK and international political coverage |
| Sport | 200 | Football, cricket, tennis, athletics |
| Tech | 200 | Technology industry, gadgets, internet |

**Structure:**
```
BBC_News_1K/
├── News Articles/          # 1,000 original full-text articles
│   ├── business/           # 200 .txt files (0.txt – 199.txt)
│   ├── entertainment/
│   ├── politics/
│   ├── sport/
│   └── tech/
└── Summaries/              # 1,000 human-written reference summaries
    ├── business/
    ├── entertainment/
    ├── politics/
    ├── sport/
    └── tech/
```

Source: [BBC News Summary on Kaggle](https://www.kaggle.com/datasets/pariza/bbc-news-summary/data)

---

## Implementation Highlights

### 🔑 Synset Caching
WordNet lookups are expensive. A dictionary-based memoization cache (`_get_synsets_cache`) stores `(token, pos, top_k) → synsets` mappings, drastically reducing redundant lookups across sentences and documents.

### 🔗 Hybrid Similarity Metric
Instead of relying on a single WordNet similarity measure, edge weights combine two complementary metrics:
```
similarity = 0.6 × Wu-Palmer + 0.4 × Path Similarity
```
Wu-Palmer captures depth-based relatedness while Path Similarity measures shortest-path distance in the taxonomy. The blend provides more robust similarity estimates.

### 📊 Frequency Prior in PageRank
The random walk injects a small frequency-based prior (`(1 - d) × 0.1 × norm_freq`) to stabilize ranking. Synsets that appear in more sentences get a slight boost, preventing orphan nodes from dominating due to graph structure artifacts.

### 🧮 PCA Salience
Rather than relying solely on synset coverage scores, PCA identifies the top-2 latent semantic dimensions across the sentence-synset matrix. Sentences that project strongly onto these principal axes capture the document's core themes, complementing the graph-based signal.

### 🔄 Collocation Handling
Bigram collocations (e.g., "United States", "prime minister") are detected via Pointwise Mutual Information (PMI) and merged with underscores before WordNet lookup. The system also falls back to head-word lookup if a full collocation isn't found in WordNet.

### 📏 From-Scratch ROUGE
ROUGE-1 and ROUGE-2 evaluation is implemented entirely from scratch — no external evaluation libraries. Computes precision, recall, and F1 for both unigram and bigram overlap.

---

## Installation

### Prerequisites
- Python 3.8+ (tested on Python 3.10)

### Setup

```bash
# Clone the repository
git clone https://github.com/Mozeel-V/wordnet-summarization.git
cd wordnet-summarization

# Install dependencies
pip install nltk numpy

# Download required NLTK data (run once)
python -c "
import nltk
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('averaged_perceptron_tagger')
nltk.download('averaged_perceptron_tagger_eng')
nltk.download('wordnet')
nltk.download('omw-1.4')
nltk.download('stopwords')
"
```

---

## Usage

### Summarize a single file

```bash
python summarizer.py path/to/article.txt
# → Writes summary to summary.txt
```

### Summarize the entire corpus

```bash
python summarizer.py BBC_News_1K/News\ Articles/
# → Generates 1,000 summary files in a Summaries/ subfolder
```

### Evaluate summaries

**Single pair:**
```bash
python evaluator.py path/to/reference.txt path/to/generated_summary.txt
```

**Entire corpus:**
```bash
python evaluator.py BBC_News_1K/Summaries/ Summaries/
# → Prints per-file, per-category, and macro-average ROUGE scores
# → Saves detailed results to a JSON file
```

---

## Evaluation

The evaluator computes **ROUGE-1** (unigram) and **ROUGE-2** (bigram) metrics:

| Metric | Precision | Recall | F1 |
|---|---|---|---|
| ROUGE-1 | Fraction of system unigrams in reference | Fraction of reference unigrams in system | Harmonic mean |
| ROUGE-2 | Fraction of system bigrams in reference | Fraction of reference bigrams in system | Harmonic mean |

Scores are reported at three levels:
- **Per-document** — individual article scores
- **Per-category** — averaged within each of the 5 categories
- **Macro-average** — overall corpus-level performance

---

## Project Structure

```
wordnet-summarization/
├── summarizer.py               # WordNet-based summarization pipeline
├── evaluator.py                # ROUGE-1 & ROUGE-2 evaluation
├── README.md                   # This file
├── BBC_News_1K/                # Dataset
│   ├── News Articles/          # 1,000 source articles (5 categories)
│   └── Summaries/              # 1,000 reference summaries
├── .gitignore
└── LICENSE
```

---

## Future Scope

- **Word Sense Disambiguation (WSD):** Currently, up to 3 synsets per token are used. Integrating a proper WSD algorithm (e.g., Lesk, or contextual embeddings) would select the correct sense, reducing noise in the synset graph.

- **Multi-Document Summarization:** Extend the pipeline to summarize clusters of related articles (e.g., all articles about a single event), leveraging cross-document synset overlap.

- **Abstractive Hybrid:** Combine the extractive WordNet-based ranking with a lightweight abstractive step (sentence compression or fusion) to produce more fluent summaries.

- **Richer Similarity Functions:** Incorporate Lin similarity, Jiang-Conrath distance, or information-content-based measures for more nuanced edge weighting.

- **Dynamic Summary Length:** Instead of a fixed 25% ratio, adapt summary length based on document complexity or redundancy (e.g., using synset diversity as a signal).

- **Cross-lingual Summarization:** WordNet's Open Multilingual Wordnet (`omw-1.4`) is already imported — extending the pipeline to non-English articles is a natural next step.

- **GPU-Accelerated Graph Operations:** For large-scale deployment, replace the O(n²) pairwise similarity computation with batched similarity on GPU, or use approximate nearest-neighbor methods.

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.