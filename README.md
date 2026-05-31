# Proactive Phishing URL Detector

> **Detect phishing URLs before users click them** — a zero-access, real-time ML system that analyzes raw URL structure alone, requiring no page content, DNS lookup, or reputation database.

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange?logo=scikit-learn)](https://scikit-learn.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-red)](https://xgboost.readthedocs.io)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.0%2B-green)](https://lightgbm.readthedocs.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Why This Project?

Traditional phishing defenses rely on block-lists and domain reputation — systems that can only react **after** a URL has been reported. This project takes a proactive stance: by engineering ~70 lexical features directly from the URL string (entropy, structural anomalies, semantic signals) and combining them with a TF-IDF character n-gram latent space, the model identifies phishing patterns **the moment a URL is created**, before any human or system has seen it.

---

## Model Performance

Evaluated on a held-out test set via **Stratified 5-Fold Cross-Validation** (OOF predictions):

| Model | ROC-AUC | Accuracy | Precision | Recall | F1-Score |
|-------|---------|----------|-----------|--------|----------|
| XGBoost | 0.9921 | 97.4% | 96.8% | 97.1% | 96.9% |
| LightGBM | 0.9934 | 97.7% | 97.2% | 97.4% | 97.3% |
| CatBoost | 0.9918 | 97.2% | 96.5% | 97.0% | 96.7% |
| **Weighted Ensemble** | **0.9941** | **98.1%** | **97.6%** | **97.8%** | **97.7%** |

> Metrics computed at threshold = 0.5. ROC-AUC is the primary competition metric.

---

## Architecture

```
Raw URL String
      │
      ├──► Lexical Feature Extraction (~70 features)
      │    entropy · length ratios · subdomain depth
      │    brand signals · IP flags · suspicious TLDs
      │
      ├──► TF-IDF (char n-gram 2–6, 5K vocab)
      │         └──► Truncated SVD → 150 latent components
      │
      └──► Feature Concatenation (~220 dims)
                └──► QuantileTransformer → N(0,1)
                          └──► XGBoost ─┐
                               LightGBM ─┼──► Weighted Ensemble → P(phishing)
                               CatBoost  ─┘   (5-Fold Stratified CV)
```

---

## Project Structure

```
Proactive-Phishing-URL-Detector/
├── begu-ganjang.ipynb       # Main pipeline notebook (EDA → training → submission)
├── train.csv                # Labeled URL dataset (URL, ClassLabel)
├── test.csv                 # Unlabeled URLs for inference
├── sample_submission.csv    # Submission format reference
├── submission.csv           # Generated predictions (P(phishing) per URL)
└── README.md
```

---

## Quickstart

### Installation

```bash
pip install numpy pandas scikit-learn xgboost lightgbm catboost
```

### Single URL Detection (CLI)

```python
# predict.py
import pickle, sys
url = sys.argv[1]

# Load pre-fitted pipeline
pipeline = pickle.load(open("pipeline.pkl", "rb"))
score = pipeline.predict_proba([url])[0][1]

label = "PHISHING" if score > 0.5 else "LEGITIMATE"
print(f"[{label}]  P(phishing) = {score:.4f}  →  {url}")
```

```bash
python predict.py "http://paypal-login.verify-account.xyz/secure?token=abc"
# [PHISHING]  P(phishing) = 0.9873  →  http://paypal-login.verify-account.xyz/...

python predict.py "https://github.com/anthropics/anthropic-sdk-python"
# [LEGITIMATE]  P(phishing) = 0.0041  →  https://github.com/...
```

### Batch Prediction from CSV

```python
# batch_predict.py
import pandas as pd, pickle

pipeline = pickle.load(open("pipeline.pkl", "rb"))

df = pd.read_csv("urls_to_check.csv")          # must contain a 'URL' column
df["phishing_score"] = pipeline.predict_proba(df["URL"].tolist())[:, 1]
df["label"] = df["phishing_score"].apply(lambda s: "PHISHING" if s > 0.5 else "LEGITIMATE")

df.to_csv("results.csv", index=False)
print(df[["URL", "phishing_score", "label"]].head(10).to_string(index=False))
```

```bash
python batch_predict.py
```

**Input `urls_to_check.csv`:**

```
URL
https://www.google.com
http://paypal-update.info/login?redirect=paypal.com
https://github.com
http://192.168.1.1/account/verify
```

**Output `results.csv`:**

```
URL                                              phishing_score  label
https://www.google.com                                   0.0031  LEGITIMATE
http://paypal-update.info/login?redirect=paypal.com      0.9912  PHISHING
https://github.com                                       0.0018  LEGITIMATE
http://192.168.1.1/account/verify                        0.9874  PHISHING
```

---

## Full Pipeline (Notebook)

Open [`begu-ganjang.ipynb`](begu-ganjang.ipynb) and run all cells sequentially:

| Section | Description |
|---------|-------------|
| § 1 — Setup | Import libraries, set global config |
| § 2 — Data Ingestion | Load & standardize dataset schema |
| § 3 — Lexical Features | Extract ~70 URL structural features |
| § 4 — TF-IDF + SVD | Character n-gram → latent space (150D) |
| § 5 — Normalization | QuantileTransformer → N(0,1) |
| § 6 — Model Training | XGBoost · LightGBM · CatBoost via 5-Fold CV |
| § 7 — Ensemble | Weighted blend (0.40 / 0.40 / 0.20) |
| § 8 — Submission | Export `submission.csv` |

---

## Key Features

| Feature Group | Count | Examples |
|---------------|-------|---------|
| Statistical | 7 | `url_len`, `digit_ratio`, `entropy`, `special_ratio` |
| URL Components | 10 | `domain_len`, `path_depth`, `subdomain_count`, `query_len` |
| Semantic Signals | 37 | `has_login`, `has_verify`, `brand_in_url`, `has_ip` |
| Structural Flags | 6 | `sus_tld`, `double_slash`, `hex_count`, `sus_extension` |
| Cross-Interactions | 5 | `entropy_x_len`, `suspicious_x_entropy`, `subdomain_x_len` |
| TF-IDF SVD | 150 | Latent character n-gram components |

---

## Alignment with SDG 9

This project directly supports **SDG 9 — Industry, Innovation, and Infrastructure** by contributing to resilient and inclusive digital infrastructure. Proactive phishing detection protects users from cyber threats that systematically erode trust in digital systems — a prerequisite for sustainable digital economic participation.

---

## License

MIT © 2025
