# 🛍️ Flipkart Review Sentiment Analysis

A complete NLP project that classifies Indian e-commerce product reviews as **Positive**, **Negative**, or **Neutral** using two approaches — a traditional ML baseline and a fine-tuned transformer model.

---

## 📊 Results

| Model | Accuracy | Macro F1 |
|---|---|---|
| TF-IDF + Logistic Regression (Baseline) | 76.56% | 76.74% |
| DistilBERT (Fine-tuned) | 79.12% | **79.29%** |
| **Improvement** | **+2.56%** | **+2.55%** |

### Per-Class F1 Scores

| Class | TF-IDF + LR | DistilBERT |
|---|---|---|
| Negative | 0.77 | 0.81 |
| Neutral | 0.70 | 0.71 |
| Positive | 0.83 | 0.85 |

---

## 🎯 Project Overview

This project performs **document-level sentiment analysis** on Flipkart product reviews — one of India's largest e-commerce platforms. The dataset presents unique real-world challenges including:

- **Code-mixed Hinglish text** (Hindi written in English script)
- **Informal writing styles** with abbreviations and slang
- **Class imbalance** (68,981 positive vs 5,283 neutral reviews)
- **Ambiguous neutral reviews** that are genuinely hard to classify

Two approaches are implemented and compared, following the methodology survey by Wankhade et al. (2022):

- **Approach A** — TF-IDF Vectorization + Logistic Regression (traditional ML baseline)
- **Approach B** — DistilBERT fine-tuning (transfer learning / transformer-based)

---

## 🗂️ Project Structure

```
sentiment-analysis/
│
├── data/
│   ├── Dataset-SA.csv            ← original Flipkart dataset
│   └── cleaned_reviews.csv       ← preprocessed & balanced dataset
│
├── models/
│   ├── tfidf_vectorizer.pkl      ← saved TF-IDF vectorizer
│   ├── logistic_regression.pkl   ← saved baseline model
│   └── distilbert_sentiment/     ← saved DistilBERT weights
│       ├── config.json
│       ├── model.safetensors
│       └── tokenizer.json
│
├── outputs/
│   ├── sentiment_distribution.png
│   ├── wordclouds.png
│   ├── confusion_matrix_baseline.png
│   ├── confusion_matrix_bert.png
│   ├── model_comparison.png
│   └── baseline_results.json
│
├── Sentiment_Analysis.ipynb      ← main notebook (Google Colab)
└── README.md
```

---

## 🔧 Tech Stack

- **Python 3.10**
- **pandas, numpy** — data manipulation
- **scikit-learn** — TF-IDF, Logistic Regression, evaluation metrics
- **HuggingFace Transformers** — DistilBERT tokenizer and model
- **PyTorch** — model training and inference
- **matplotlib, seaborn** — visualizations
- **WordCloud** — text visualization
- **Gradio** — interactive demo
- **Google Colab** — cloud GPU training (T4)

---

## 📁 Dataset

**Source:** [Flipkart Product Customer Reviews — Kaggle](https://www.kaggle.com/datasets/niraliivaghani/flipkart-product-customer-reviews-dataset)

| Stat | Value |
|---|---|
| Original reviews | 92,802 |
| After cleaning | 92,791 |
| After balancing | 15,849 |
| Classes | 3 (positive / negative / neutral) |
| Samples per class | 5,283 |

**Label mapping:**
- ⭐⭐⭐⭐⭐ 4-5 stars → Positive
- ⭐⭐⭐ 3 stars → Neutral
- ⭐⭐ 1-2 stars → Negative

---

## 🚀 How to Run

### Option 1 — Google Colab (Recommended)
1. Open `Sentiment_Analysis.ipynb` in Google Colab
2. Go to **Runtime → Change Runtime Type → T4 GPU**
3. Run all cells top to bottom

### Option 2 — Local Setup
```bash
# Clone the repo
git clone https://github.com/yourusername/flipkart-sentiment-analysis
cd flipkart-sentiment-analysis

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Mac/Linux
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt

# Run notebook
jupyter notebook Sentiment_Analysis.ipynb
```

### Requirements
```
transformers==4.40.0
torch==2.3.0
scikit-learn==1.4.0
pandas==2.2.0
numpy==1.26.0
matplotlib==3.8.0
seaborn==0.13.0
wordcloud==1.9.3
gradio==4.31.0
datasets==2.19.0
```

---

## 🧠 Methodology

### Step 1 — Data Preprocessing
- Removed HTML tags, URLs, special characters
- Converted to lowercase
- Removed duplicate reviews
- Handled class imbalance via downsampling

### Step 2 — Approach A: TF-IDF + Logistic Regression
```
Raw Text → Clean → TF-IDF Vectorizer (50k features, unigrams+bigrams)
        → Logistic Regression → Sentiment Label
```
- Fast to train (seconds)
- Interpretable — can inspect word weights
- Treats text as bag of words — loses word order

### Step 3 — Approach B: DistilBERT Fine-tuning
```
Raw Text → Clean → DistilBERT Tokenizer → DistilBERT + Classification Head
        → Fine-tune 3 epochs → Sentiment Label
```
- Understands context and word order
- Handles negation ("not good" ≠ "good")
- Pre-trained on Wikipedia + BookCorpus
- Fine-tuned for 3 epochs on T4 GPU (~20 minutes)

### Step 4 — Evaluation
- Accuracy and Macro F1 Score
- Confusion Matrix
- Per-class Precision, Recall, F1
- Manual error analysis

---

## 📈 Key Findings

**1. DistilBERT outperforms the baseline by +2.55% F1**
Confirming that contextual understanding improves sentiment classification over bag-of-words approaches.

**2. Neutral class is hardest to classify for both models**
TF-IDF F1=0.70, DistilBERT F1=0.71 — neutral reviews genuinely contain mixed signals and are ambiguous even for humans.

**3. Positive reviews are easiest to detect**
TF-IDF F1=0.83, DistilBERT F1=0.85 — clear positive vocabulary ("amazing", "excellent", "best") makes these reviews distinctive.

**4. Indian dataset presents unique NLP challenges**
Flipkart reviews contain code-mixed Hinglish text (e.g. "bahut accha product hai"), regional abbreviations, and informal writing patterns not well-represented in Western NLP benchmarks.

---

## 🔍 Error Analysis

The most common error pattern for both models was **Neutral misclassified as Positive or Negative** — consistent with research showing neutral sentiment is the hardest class in 3-way sentiment classification (Wankhade et al., 2022).

Example errors:
```
Review:    "it's okay i guess, not bad not great"
Actual:    neutral
Predicted: negative  ← model picked up on "not bad not great"

Review:    "average product, works as described"
Actual:    neutral
Predicted: positive  ← "works as described" confused the model
```

---

## 🌟 Limitations and Future Work

- **Aspect-level analysis** — separately classify battery life, camera quality, delivery speed rather than one label per review
- **Hinglish handling** — fine-tune a multilingual model (mBERT or MuRIL) to better handle code-mixed text
- **Larger dataset** — neutral class was severely underrepresented (5,283 vs 68,981 positive); more neutral data would improve performance
- **Sarcasm detection** — current models fail on sarcastic reviews like "Oh great, another product that broke in a week"

---

## 📚 Reference

Wankhade, M., Rao, A. C. S., & Kulkarni, C. (2022). A survey on sentiment analysis methods, applications, and challenges. *Artificial Intelligence Review*. https://doi.org/10.1007/s10462-022-10144-1


