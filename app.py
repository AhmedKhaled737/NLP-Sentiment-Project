import re
import joblib
import nltk
import gradio as gr
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

try:
    import spaces  # type: ignore
    gpu_decorator = spaces.GPU
except ImportError:
    gpu_decorator = lambda fn: fn

# Download required NLTK resources (runs once)
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

#  Load model and vectorizer 
model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

# Negation Polarity Shifting 
negation_prefixes = ("not_", "never_")
damping_factor = 0.25
blend_ratio = 0.50

for token, idx in vectorizer.vocabulary_.items():
    for prefix in negation_prefixes:
        if token.startswith(prefix):
            base_word = token[len(prefix):]
            if base_word in vectorizer.vocabulary_:
                base_idx = vectorizer.vocabulary_[base_word]
                base_weight = model.coef_[0][base_idx]
                current_weight = model.coef_[0][idx]
                
                inverted_weight = -damping_factor * base_weight
                model.coef_[0][idx] = (1 - blend_ratio) * current_weight + blend_ratio * inverted_weight
            break

negation_words = {"no", "not", "nor", "never"}
stop_words = set(stopwords.words("english")) - negation_words
lemmatizer = WordNetLemmatizer()


def clean_review(text: str) -> str:
    # 1. Lowercasing
    text = text.lower()
    # 2. Remove HTML tags and URLs
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    # 3. Expand negation contractions
    text = re.sub(r"\bcan't\b", "can not", text)
    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"\bcannot\b", "can not", text)
    text = re.sub(r"n't\b", " not", text)
    # 4. Keep English letters and spaces only
    text = re.sub(r"[^a-z\s]", " ", text)
    # 5. Tokenize, remove stopwords, and lemmatize
    tokens = [
        lemmatizer.lemmatize(word)
        for word in text.split()
        if word not in stop_words and len(word) > 1
    ]
    # 6. Negation Tagging (e.g., not bad -> not_bad)
    tagged_tokens = []
    i = 0
    while i < len(tokens):
        if tokens[i] in negation_words and i + 1 < len(tokens) and tokens[i + 1] not in negation_words:
            tagged_tokens.append(f"{tokens[i]}_{tokens[i + 1]}")
            i += 2
        else:
            tagged_tokens.append(tokens[i])
            i += 1
    return " ".join(tagged_tokens)

@gpu_decorator
def analyze_sentiment(review_text: str):
    """Preprocess input text, vectorize it, and return sentiment probabilities."""
    if not review_text or not review_text.strip():
        return {"Positive": 0.0, "Negative": 0.0}, "Please enter a review to analyze."

    cleaned_text = clean_review(review_text)
    vectorized_text = vectorizer.transform([cleaned_text])
    probs = model.predict_proba(vectorized_text)[0]

    # Map probabilities to class labels (0 = Negative, 1 = Positive)
    scores = {
        "Positive": float(probs[1]),
        "Negative": float(probs[0]),
    }
    return scores, cleaned_text


# Build interactive Gradio interface
with gr.Blocks(title="IMDB Sentiment Analyzer") as demo:
    gr.Markdown(
        """
        # IMDB Movie Review Sentiment Analysis
        Enter any movie review below to predict whether the sentiment is **Positive** or **Negative** using **TF-IDF (Unigrams + Bigrams)** and **Logistic Regression** (~90% Accuracy).
        """
    )

    with gr.Row():
        with gr.Column():
            input_box = gr.Textbox(
                label="Movie Review",
                placeholder="Type or paste a movie review here...",
                lines=5,
            )
            with gr.Row():
                clear_btn = gr.ClearButton(value="Clear")
                submit_btn = gr.Button("Analyze Sentiment", variant="primary")

        with gr.Column():
            sentiment_output = gr.Label(label="Predicted Sentiment & Confidence", num_top_classes=2)
            cleaned_output = gr.Textbox(
               label="Preprocessed Text (Regex + Stopwords + Lemmatization + Negation Tagging)",
               lines=4,
               interactive=False,
            )

    # Ready-to-click examples (including negation cases for live demo)
    gr.Examples(
        examples=[
            ["This movie was absolutely fantastic! Great acting and an amazing storyline."],
            ["Worst film I have ever seen. A complete waste of time and money."],
            ["The plot was not good at all and the ending felt very boring."],
            ["Not bad at all, I actually enjoyed watching every minute of it!"],
        ],
        inputs=input_box,
    )

    submit_btn.click(
        fn=analyze_sentiment,
        inputs=input_box,
        outputs=[sentiment_output, cleaned_output],
    )
    clear_btn.add([input_box, sentiment_output, cleaned_output])

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft())