# Hệ thống Phân tích Cảm xúc Mạng xã hội Việt Nam
## Vietnamese Social Media Sentiment Analysis System

A complete NLP pipeline for classifying Vietnamese social media comments
(Facebook, Shopee, YouTube) into **Tích cực / Tiêu cực / Trung lập**
(Positive / Negative / Neutral).

---

## Features

- **Full social-media preprocessing**: emoji → sentiment words, teen code conversion,
  repeated-char normalization, hashtag/mention stripping
- **Three models**: Complement Naive Bayes · LinearSVC (calibrated) · BiLSTM + Self-Attention
- **Automatic fallback**: underthesea → pyvi → whitespace tokenizer
- **Real Vietnamese social media dataset**: 9 941 product/service reviews from thegioididong.com
- **4-page Streamlit dashboard**: single inference, batch CSV upload, model comparison,
  data exploration

---

## Project Structure

```
social_media_sentiment/
├── data/
│   ├── lexicons/           # teen_dict.json, emoji_sentiment.json, stopwords
│   ├── processed/          # cleaned data (auto-generated)
│   ├── fetch_data.py       # download real dataset from HuggingFace
│   └── social_media_raw.csv  # 9941-row real Vietnamese comments dataset
├── src/
│   ├── preprocess.py       # SocialMediaTextProcessor
│   ├── feature_extraction.py  # TF-IDF + Word2Vec
│   ├── evaluate.py         # metrics, plots, word clouds
│   ├── train.py            # CLI training entry point
│   └── models/
│       ├── naive_bayes.py
│       ├── svm_model.py
│       └── bilstm_model.py
├── app/
│   └── streamlit_app.py    # Streamlit dashboard
├── results/                # saved models, CSV, charts (auto-generated)
├── requirements.txt
└── README.md
```

---

## Setup

```bash
# 1. Create and activate a virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Install underthesea
pip install underthesea
```

---

## Training

Train all three models:
```bash
python src/train.py --models all
```

Train specific models:
```bash
python src/train.py --models nb svm
python src/train.py --models bilstm --epochs 15
```

Re-evaluate previously saved models:
```bash
python src/train.py --evaluate-only
```

Force re-run preprocessing even if cached file exists:
```bash
python src/train.py --models all --force-preprocess
```

---

## Launching the Dashboard

```bash
streamlit run app/streamlit_app.py
```

Open `http://localhost:8501` in your browser.

### Dashboard Pages

| Page | Description |
|------|-------------|
| 🔍 Phân tích cảm xúc | Analyze a single comment; shows label, probabilities, preprocessing diff |
| 📂 Phân tích hàng loạt | Upload CSV, analyze all rows, download results with charts |
| ⚖️ So sánh mô hình | Metrics table, F1 bar chart, confusion matrices side-by-side |
| 🔬 Khám phá dữ liệu | Label distribution, text length histogram, top words, word clouds |

---

## Dataset

**Source:** `thanhchauns2/vietnamese-sentiment-analysis` (HuggingFace)
**9 941 real Vietnamese product/service reviews**, filtered to ≤ 500 characters.
Star ratings are mapped to three sentiment classes:

| Label | Stars | Count | % |
|-------|-------|-------|---|
| Tích cực (Positive) | 4–5 ⭐ | 6 288 | 63.3% |
| Tiêu cực (Negative) | 1–2 ⭐ | 2 391 | 24.1% |
| Trung lập (Neutral) | 3 ⭐ | 1 262 | 12.7% |

To re-download the dataset:
```bash
python data/fetch_data.py
```

---

## Results

After training, the following files are created under `results/`:

```
results/
├── comparison.csv              # metrics for all 3 models
├── tfidf_vectorizer.pkl
├── word2vec.model
├── naive_bayes.pkl
├── svm_model.pkl
├── bilstm_best.pt
├── bilstm_trainer.pkl
├── confusion_matrices/
│   ├── naive_bayes_cm.png
│   ├── svm_cm.png
│   └── bilstm_cm.png
└── charts/
    ├── naive_bayes_roc.png
    ├── svm_roc.png
    ├── bilstm_roc.png
    ├── model_comparison.png
    ├── wordcloud_positive.png
    ├── wordcloud_negative.png
    └── wordcloud_neutral.png
```

---

## Model Details

### Naive Bayes (ComplementNB)
- Features: TF-IDF (15 000 features, 1-3 grams)
- Grid search: α ∈ {0.1, 0.5, 1.0, 2.0}
- Best for: fast baseline, low-resource scenarios

### SVM (LinearSVC + CalibratedClassifierCV)
- Features: TF-IDF
- Grid search: C ∈ {0.01, 0.1, 1.0, 10.0}
- Best for: balanced speed/accuracy tradeoff

### BiLSTM + Self-Attention
- Architecture: Embedding → BiLSTM(256, 2 layers) → Dot-product Attention → LayerNorm → FC
- Pre-trained Word2Vec embeddings (150-dim, skip-gram)
- Training: Adam, CosineAnnealingLR, early stopping (patience=4)
- Best for: context-aware classification on larger datasets

---

## Preprocessing Pipeline

```
Raw text
  → extract_emoji_sentiment   "😍" → "yêu thích"
  → normalize_unicode         NFC + lowercase
  → remove_noise              URLs, @mentions, #hashtags, HTML
  → normalize_repeated_chars  "đẹppppp" → "đẹp"
  → convert_teen_code         "k" → "không", "ship" → "giao hàng"
  → normalize_whitespace
  → tokenize (underthesea)
  → remove_stopwords          (preserves sentiment-bearing words)
```

---

## Requirements

- Python 3.9+
- PyTorch 2.0+ (CPU works; GPU recommended for BiLSTM)
- See `requirements.txt` for full list

---

## Dashboard Screenshots

*After running training, the dashboard displays:*

1. **Single analysis**: color-coded sentiment label, probability bars, before/after preprocessing
2. **Batch analysis**: results table, pie chart, optional timeline and platform breakdowns
3. **Model comparison**: metrics table highlighted with best values, confusion matrix images
4. **Data exploration**: label bar chart, token-length histogram, top-20-words tabs, word clouds
