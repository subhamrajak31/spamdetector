# SpamGuard — Phase 1: Data Engineering and NLP

A lightweight, reproducible SMS spam-classification project. This repository is
being built in three gated phases. Phase 1 covers dataset ingestion, EDA,
conservative text normalization, Count/TF-IDF vectorization, and leakage-safe
stratified splitting. Model selection and the Streamlit app come later.

## 1. Environment setup (Windows PowerShell)

Open this folder in VS Code. In the VS Code terminal, run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[test]"
python -m ipykernel install --user --name spamguard --display-name "Python (SpamGuard)"
```

If PowerShell blocks activation for this terminal, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Use `python` from the activated environment. Avoid typing a manually copied
`/c:/...` path or `python -m python -m pip`; the command is simply
`python -m pip ...`.

## 2. Dataset

Download the **SMS Spam Collection Dataset** from Kaggle (search that exact
title; the commonly used Kaggle dataset is published under `uciml`). Extract
its `spam.csv` file into `data/raw/`, so the path is:

```text
data/raw/spam.csv
```

The loader also supports the original UCI tab-separated `SMSSpamCollection`
file. Keep the raw dataset local; it is excluded from Git by `.gitignore`.

## 3. Verify the data loader

```powershell
python scripts/validate_dataset.py
```

The command reports rows, missing values, exact duplicates, cleaned rows, and
class counts. Do not proceed to the notebook until it ends with
`Dataset validation: PASSED`.

## 4. Run the Phase 1 notebook

In VS Code, open `notebooks/01_phase1_eda.ipynb`. Select the kernel named
**Python (SpamGuard)**. Run cells from top to bottom. The notebook:

- audits missing values and duplicates before cleaning;
- reports class distribution and message-length statistics;
- plots class balance, message lengths, and frequent words;
- compares raw and normalized text;
- demonstrates CountVectorizer and TfidfVectorizer with unigram and bigram
  features;
- splits the cleaned data with stratification before fitting vectorizers.

The vectorizer is fitted only on `X_train`; `X_test` is only transformed. This
prevents vocabulary/IDF leakage from the test set.

## 5. Tests

```powershell
python -m pytest -q
```

## Phase 1 design notes

- We preserve duplicates during initial loading so EDA can quantify them.
- Exact duplicate `(label, message)` rows are removed in `clean_dataset`.
- We retain negation and ordinary words; broad stop-word removal or stemming
  can erase useful SMS signals.
- URL, email, and standalone digit sequences become stable tokens. Raw and
  normalized text are both compared rather than assuming normalization helps.
- Count and TF-IDF features are tested with `(1, 1)` and `(1, 2)` n-gram ranges.
- The split uses `stratify=y`, a fixed seed, and occurs before vectorizer fit.

## Current status

Phase 1 starter implementation is ready. Genuine dataset statistics and
vectorizer outputs will be produced after the local Kaggle file is added and
this notebook is executed. No performance metrics are claimed at this stage.
