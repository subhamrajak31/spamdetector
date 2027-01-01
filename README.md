# 🛡️ SpamDetector

## 🌐 Live Demo

Try SpamDetector here:

https://spamdetector-apexsm.streamlit.app/


### End-to-End SMS Spam Classification Using NLP and Machine Learning

SpamDetector is a machine learning application that classifies SMS messages as **SPAM** or **HAM (legitimate)** using Natural Language Processing and Scikit-learn.

The project covers the complete ML lifecycle, from data engineering and NLP experiments to model selection, deployment-oriented inference and an interactive Streamlit application.

**GitHub:** [subhamrajak31/spamdetector](https://github.com/subhamrajak31/spamdetector)

---

## 🚀 Key Features

- Real-time SMS spam classification.
- Custom text normalization and TF-IDF feature extraction.
- Comparison of nine machine learning algorithms.
- Stratified cross-validation and hyperparameter optimization.
- Saved and reusable Scikit-learn prediction pipeline.
- Configurable LinearSVC decision threshold.
- Model performance dashboard.
- Confusion matrix and evaluation visualizations.
- Input validation and automated tests.
- Lightweight application with no paid APIs or external inference services.

## 📊 Final Model Performance

The selected model was evaluated on an untouched test dataset containing 1,032 SMS messages.

| Evaluation Metric | Test Result |
|---|---:|
| Accuracy | **98.74%** |
| Spam Precision | **96.75%** |
| Spam Recall | **92.97%** |
| Spam F1-score | **94.82%** |
| ROC-AUC | **99.42%** |
| Average Precision | **98.05%** |

### Confusion Matrix

| Actual / Predicted | HAM | SPAM |
|---|---:|---:|
| HAM | 900 | 4 |
| SPAM | 9 | 119 |

Out of 128 actual spam messages, the model correctly identified 119. It incorrectly classified 4 legitimate messages as spam.

### Important evaluation note

The final test dataset was kept separate from model training and cross-validation.

The reported evaluation results represent the selected model's performance on this held-out test set.

---

## 🧠 Machine Learning Experiments

Nine algorithms were implemented and compared through stratified five-fold cross-validation.

### Initial Algorithm Comparison

| Algorithm | Best Initial Spam F1 |
|---|---:|
| SGDClassifier | 94.20% |
| LinearSVC | 94.09% |
| Multinomial Naive Bayes | 93.49% |
| Complement Naive Bayes | 92.25% |
| Logistic Regression | 91.60% |
| Random Forest | 89.20% |
| Decision Tree | 88.16% |
| Bernoulli Naive Bayes | 86.42% |
| DummyClassifier | 0.00% |

### Hyperparameter Optimization

Five promising classifiers were further tuned using GridSearchCV.

| Algorithm | Best Tuned CV Spam F1 |
|---|---:|
| LinearSVC | **94.25%** |
| SGDClassifier | 94.20% |
| Multinomial Naive Bayes | 93.82% |
| Logistic Regression | 92.67% |
| Complement Naive Bayes | 92.55% |

The selected LinearSVC configuration achieved the best tuned cross-validation F1 among the five shortlisted classifiers.

## 🔬 Selected Model Configuration

**Classifier:** LinearSVC

**Feature Extraction:** TF-IDF Vectorizer

| Parameter | Value |
|---|---|
| N-gram range | (1, 2) |
| Minimum document frequency | 2 |
| Regularization parameter (C) | 10.0 |
| Class weighting | None |
| Decision threshold | -0.0772 |

The decision threshold was investigated using out-of-fold predictions.

The decision score is not a calibrated probability.

### Final Prediction Architecture

```text
Raw SMS Message
       |
       v
Text Normalization
       |
       v
TF-IDF Vectorization
       |
       v
LinearSVC Classifier
       |
       v
Decision Threshold
       |
       v
HAM / SPAM Prediction
```

The entire fitted preprocessing and classification pipeline is serialized using Joblib.

---

## 📁 Dataset

**Dataset:** SMS Spam Collection

The public dataset contains labelled SMS messages.

### Dataset Statistics

| Property | Value |
|---|---:|
| Original records | 5,572 |
| Cleaned records | 5,158 |
| HAM messages | 4,516 |
| SPAM messages | 642 |
| Training records | 4,126 |
| Testing records | 1,032 |

The dataset was cleaned by handling duplicates and normalizing labels and messages.

The raw dataset is intentionally not included in this repository.

For reproduction of the training experiments, download the SMS Spam Collection dataset from Kaggle (`uciml`) and place the CSV inside:

```text
data/raw/spam.csv
```

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| NumPy | Numerical operations |
| Pandas | Data processing |
| Scikit-learn | ML algorithms and NLP |
| Matplotlib | Data visualization |
| Streamlit | Interactive application |
| Joblib | Model serialization |
| Jupyter | Experiments and EDA |
| Pytest | Automated testing |
| Git & GitHub | Version control |

---

## 🏗️ Project Structure

```text
spamdetector/
│
├── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_phase1_eda.ipynb
│   └── 02_phase2_model_experiments.ipynb
│
├── src/
│   └── spamguard/
│       ├── __init__.py
│       ├── data.py
│       ├── preprocessing.py
│       ├── vectorization.py
│       └── prediction.py
│
├── models/
│   ├── spamdetector_model.joblib
│   └── model_metadata.json
│
├── reports/
│   └── phase2/
│
├── scripts/
│
├── tests/
│
├── requirements.txt
├── pyproject.toml
└── README.md
```

---

## ⚙️ Local Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/subhamrajak31/spamdetector.git
cd spamdetector
```

### 2. Create a virtual environment

Windows PowerShell:

```powershell
py -3.14 -m venv .venv
```

### 3. Activate the environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

### 5. Run the application

```powershell
python -m streamlit run app.py
```

Open the local URL displayed in the terminal, usually:

```text
http://localhost:8501
```

---

## 🧪 Run Automated Tests

Execute:

```powershell
python -m pytest -v
```

The project currently has **28 passing automated tests** covering data processing, preprocessing, model prediction and application functionality.

---

## 🔐 Privacy

- No paid APIs or external inference services.
- No raw SMS messages are stored by default.
- No external LLM inference.
- Predictions are generated using the locally loaded ML model.

---

## ⚠️ Limitations

- Performance depends on the characteristics of the training dataset.
- New spam patterns and domain shifts may affect predictions.
- The decision score is not a calibrated probability.
- HAM classification does not guarantee that a message is safe.
- The model is intended for educational and practical demonstration purposes.

---

## 🔮 Future Improvements

- Improved model monitoring.
- Additional multilingual SMS datasets.
- Further evaluation on newer spam messages.
- Optional privacy-conscious prediction analytics.

---

## 👨‍💻 Author

**Subham Rajak**

B.Tech — Industrial and Systems Engineering  
IIT Kharagpur

GitHub: [@subhamrajak31](https://github.com/subhamrajak31)

---

*Built as an end-to-end Machine Learning and NLP engineering project.*
