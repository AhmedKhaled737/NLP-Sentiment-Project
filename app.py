import re
import joblib
import nltk
import gradio as gr
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download required NLTK resources (runs once)
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

# Load trained model and TF-IDF vectorizer
model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

# Prepare stopwords while preserving negation words
negation_words = {"no", "not", "nor", "never"}
stop_words = set(stopwords.words("english")) - negation_words
lemmatizer = WordNetLemmatizer()


def clean_review(text: str) -> str:
    """Apply the exact preprocessing pipeline used during training."""
    # 1. Lowercasing
    text = text.lower()
    # 2. Remove HTML tags
    text = re.sub(r"<.*?>", " ", text)
    # 3. Remove URLs
    text = re.sub(r"http\S+|www\S+", " ", text)
    # 4. Expand negation contractions (e.g., don't -> do not)
    text = re.sub(r"n't\b", " not", text)
    # 5. Keep English letters and spaces only
    text = re.sub(r"[^a-z\s]", " ", text)
    # 6. Tokenize, remove stopwords, and apply lemmatization
    tokens = text.split()
    cleaned_tokens = [
        lemmatizer.lemmatize(word)
        for word in tokens
        if word not in stop_words and len(word) > 1
    ]
    return " ".join(cleaned_tokens)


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
                label="Preprocessed Text (Regex + Stopwords + Lemmatization)",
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