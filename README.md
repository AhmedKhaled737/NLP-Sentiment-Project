# IMDB Movie Review Sentiment Analysis

An end-to-end Natural Language Processing (NLP) project that classifies movie reviews as **Positive** or **Negative** using classical Machine Learning and text representation techniques, deployed as an interactive web app on Hugging Face Spaces.

**Live Demo:** [Try the App on Hugging Face Spaces](https://huggingface.co/spaces/Ahmed-khaled-373/NLP-Sentiment-Project)

---

## Dataset
* **Source:** [IMDB Dataset of 50K Movie Reviews (Kaggle)](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)
* **Size:** 50,000 labeled reviews (balanced 50% Positive / 50% Negative).
* **Cleaning:** Removed duplicate reviews prior to splitting to prevent data leakage.

---

## NLP Pipeline
1. **Text Preprocessing (`NLTK` & `Regex`):**
   * Lowercasing all text.
   * Stripping HTML tags (e.g., `<br />`) and URLs.
   * Expanding negation contractions (`n't` -> `not`).
   * Removing punctuation and non-alphabetic characters.
   * Removing English stopwords while **preserving negation words** (`no`, `not`, `nor`, `never`).
   * Applying **WordNet Lemmatization**.
2. **Feature Extraction:**
   * Compared **Bag of Words (`CountVectorizer`)** vs. **TF-IDF (`TfidfVectorizer`)** using Unigrams & Bigrams (`ngram_range=(1, 2)`, `max_features=25,000`).
3. **Modeling & Selection:**
   * Evaluated **Logistic Regression**, **Linear SVM**, and **Multinomial Naive Bayes** on both feature representations (80/20 stratified train-test split).
   * **TF-IDF** consistently outperformed BoW across all three models.
   * Deployed **TF-IDF + Logistic Regression (~90% Accuracy)** as it provides top-tier accuracy alongside calibrated probability scores (`predict_proba`) for confidence display.

---

## Project Structure
```text
NLP-Sentiment-Project/
├── Sentiment_Analysis_IMDB.ipynb   # Full EDA, preprocessing, model comparison & evaluation
├── app.py                          # Interactive Gradio web application
├── requirements.txt                # Project dependencies
├── sentiment_model.pkl             # Trained Logistic Regression model
├── tfidf_vectorizer.pkl            # Fitted TF-IDF vectorizer
└── README.md                       # Project documentation
```

---

## Run Locally
```bash
# 1. Clone the repository
git clone [https://github.com/AhmedKhaled737/NLP-Sentiment-Project.git](https://github.com/AhmedKhaled737/NLP-Sentiment-Project.git)
cd NLP-Sentiment-Project

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the Gradio app
python app.py
```

Then open `http://127.0.0.1:7860` in your browser.