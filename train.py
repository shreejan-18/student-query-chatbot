"""
train.py
--------
Trains the NLP intent classification model for the AI Student Query Chatbot.
Pipeline:
    1. Load labeled Q&A intent dataset (data/college_faq.json).
    2. Normalize and clean text (lowercase, strip punctuation, remove stopwords).
    3. Vectorize text using TF-IDF (1-2 n-grams).
    4. Train a Logistic Regression multi-class classifier.
    5. Serialize the trained pipeline and intent-to-response dictionary.
"""

import json
import re
import string
import joblib
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# Ensure NLTK English stopwords corpus is available locally
nltk.download("stopwords", quiet=True)
STOP_WORDS = set(stopwords.words("english"))


def clean_text(text: str) -> str:
    """
    Normalize raw user or training text for consistent feature extraction.

    Args:
        text (str): Raw input sentence.

    Returns:
        str: Lowercased, punctuation-free, stopword-filtered string.
    """
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [word for word in text.split() if word not in STOP_WORDS]
    # Preserve original cleaned text if all words were stopwords (e.g., "hi")
    return " ".join(tokens) if tokens else text


def train_chatbot(
    dataset_path: str = "data/college_faq.json",
    output_model_path: str = "chatbot_model.joblib",
) -> None:
    """
    Load intent dataset, train the TF-IDF + Logistic Regression pipeline,
    and save artifacts to disk.

    Args:
        dataset_path (str): Path to JSON file containing intent definitions.
        output_model_path (str): Destination file path for serialized model.
    """
    with open(dataset_path, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    training_sentences = []
    training_labels = []
    response_map = {}

    for intent in dataset["intents"]:
        tag = intent["tag"]
        response_map[tag] = intent["responses"]

        for pattern in intent["patterns"]:
            training_sentences.append(clean_text(pattern))
            training_labels.append(tag)

    # Build scikit-learn pipeline combining TF-IDF features and Logistic Regression
    model_pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
        ("clf", LogisticRegression(max_iter=1000, C=5.0, random_state=42)),
    ])

    model_pipeline.fit(training_sentences, training_labels)

    # Persist both the trained classifier pipeline and response lookup dictionary
    joblib.dump(
        {"pipeline": model_pipeline, "response_map": response_map},
        output_model_path,
    )
    print(f"[SUCCESS] Trained on {len(training_sentences)} patterns across {len(response_map)} intents.")
    print(f"[SUCCESS] Saved model artifacts to '{output_model_path}'.")


if __name__ == "__main__":
    train_chatbot()
