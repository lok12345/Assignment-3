"""
ISY503 NLP Sentiment Analysis - Training Script
Put this file in the same folder as your .review dataset files, then run:

    python train_model.py

It creates:
    model.pkl
    training_results.txt
"""

import re
import glob
import pickle
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


def extract_review_text(file_path: str):
    """Extract review_text blocks from the Amazon .review files."""
    text = Path(file_path).read_text(encoding="utf-8", errors="ignore")
    reviews = re.findall(r"<review_text>\s*(.*?)\s*</review_text>", text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = []
    for review in reviews:
        review = re.sub(r"<.*?>", " ", review)
        review = re.sub(r"\s+", " ", review).strip()
        if len(review.split()) >= 5:  # outlier removal: remove very short/wrong reviews
            cleaned.append(review)
    return cleaned


def load_dataset():
    """Load all positive and negative .review files from current folder."""
    rows = []
    files = glob.glob("*.review")

    if not files:
        raise FileNotFoundError("No .review files found. Put positive.review and negative.review files in this folder.")

    for file_path in files:
        name = Path(file_path).name.lower()
        if name.startswith("positive"):
            label = "Positive review"
        elif name.startswith("negative"):
            label = "Negative review"
        else:
            continue

        for review_text in extract_review_text(file_path):
            rows.append({"review": review_text, "sentiment": label, "source_file": file_path})

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("No valid reviews were extracted from the .review files.")

    # Randomise / mix data
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    df.to_csv("data.csv", index=False)
    return df


def main():
    print("Loading dataset...")
    df = load_dataset()
    print(f"Loaded {len(df)} reviews")
    print(df["sentiment"].value_counts())

    X = df["review"]
    y = df["sentiment"]

    # Split into training, validation and test sets
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    # Model pipeline: clean/tokenize/encode words with TF-IDF + Logistic Regression classifier
    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=30000,
            min_df=2
        )),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ])

    print("Training model...")
    model.fit(X_train, y_train)

    val_pred = model.predict(X_val)
    test_pred = model.predict(X_test)
    val_acc = accuracy_score(y_val, val_pred)
    test_acc = accuracy_score(y_test, test_pred)

    print(f"Validation accuracy: {val_acc:.4f}")
    print(f"Test accuracy: {test_acc:.4f}")

    with open("model.pkl", "wb") as f:
        pickle.dump(model, f)

    report = []
    report.append("ISY503 NLP Sentiment Analysis Training Results\n")
    report.append(f"Total reviews used: {len(df)}\n")
    report.append(f"Training set: {len(X_train)}\n")
    report.append(f"Validation set: {len(X_val)}\n")
    report.append(f"Test set: {len(X_test)}\n")
    report.append(f"Validation accuracy: {val_acc:.4f}\n")
    report.append(f"Test accuracy: {test_acc:.4f}\n\n")
    report.append("Classification Report:\n")
    report.append(classification_report(y_test, test_pred))
    report.append("\nConfusion Matrix:\n")
    report.append(str(confusion_matrix(y_test, test_pred)))

    Path("training_results.txt").write_text("".join(report), encoding="utf-8")

    print("Done! Created model.pkl, data.csv, and training_results.txt")
    print("Now run: python app.py")


if __name__ == "__main__":
    main()
