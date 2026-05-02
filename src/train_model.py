"""
ISY503 Assessment 3 - NLP Sentiment Analysis
Trains a neural-network sentiment model from Amazon review data.

Usage:
    python src/train_model.py --input data/amazon_reviews_4_categories.csv
"""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

from model_utils import SentimentNeuralNetwork, clean_text


def load_and_prepare(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.dropna(subset=["review_text", "sentiment"])
    df["clean_text"] = df["review_text"].apply(clean_text)
    df["label"] = df["sentiment"].map({"negative": 0, "positive": 1})
    df["word_count"] = df["clean_text"].str.split().str.len()

    # Outlier removal: removes very short, empty, or extremely long/noisy reviews.
    df = df[(df["word_count"] >= 5) & (df["word_count"] <= 700)].copy()
    df = df.drop_duplicates(subset=["clean_text", "label"])
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/amazon_reviews_4_categories.csv")
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()

    torch.set_num_threads(1)
    base_dir = Path(__file__).resolve().parents[1]
    input_path = base_dir / args.input
    model_dir = base_dir / "models"
    data_dir = base_dir / "data"
    model_dir.mkdir(exist_ok=True)

    df = load_and_prepare(input_path)

    train_df, temp_df = train_test_split(df, test_size=0.30, random_state=42, stratify=df["label"])
    val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=42, stratify=temp_df["label"])

    train_df.to_csv(data_dir / "train_split.csv", index=False)
    val_df.to_csv(data_dir / "validation_split.csv", index=False)
    test_df.to_csv(data_dir / "test_split.csv", index=False)

    # Word encoding: TF-IDF converts cleaned words into numeric features.
    vectorizer = TfidfVectorizer(max_features=4000, ngram_range=(1, 2), min_df=2, max_df=0.95, stop_words="english")
    X_train = vectorizer.fit_transform(train_df["clean_text"]).astype("float32").toarray()
    X_val = vectorizer.transform(val_df["clean_text"]).astype("float32").toarray()
    X_test = vectorizer.transform(test_df["clean_text"]).astype("float32").toarray()
    y_train = train_df["label"].values.astype("float32")
    y_val = val_df["label"].values.astype("int64")
    y_test = test_df["label"].values.astype("int64")

    model = SentimentNeuralNetwork(X_train.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=1e-3)
    criterion = nn.BCEWithLogitsLoss()
    loader = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)), batch_size=128, shuffle=True)

    history = []
    best_acc = 0
    best_state = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0
        total_n = 0
        for xb, yb in loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(yb)
            total_n += len(yb)

        model.eval()
        with torch.no_grad():
            val_logits = model(torch.from_numpy(X_val))
            val_pred = (torch.sigmoid(val_logits).numpy() >= 0.5).astype(int)
        val_acc = accuracy_score(y_val, val_pred)
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = model.state_dict()
        history.append({"epoch": epoch, "train_loss": round(total_loss / total_n, 4), "val_accuracy": round(float(val_acc), 4)})
        print(history[-1])

    if best_state is not None:
        model.load_state_dict(best_state)

    with torch.no_grad():
        test_logits = model(torch.from_numpy(X_test))
        test_pred = (torch.sigmoid(test_logits).numpy() >= 0.5).astype(int)

    accuracy = accuracy_score(y_test, test_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, test_pred, average="binary")
    metrics = {
        "dataset_rows_after_cleaning": int(len(df)),
        "train_size": int(len(train_df)),
        "validation_size": int(len(val_df)),
        "test_size": int(len(test_df)),
        "word_encoding": "TF-IDF unigram/bigram numeric word encoding",
        "label_encoding": {"negative": 0, "positive": 1},
        "model_type": "PyTorch neural network classifier (input layer to sigmoid output neuron)",
        "test_accuracy": round(float(accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "confusion_matrix": confusion_matrix(y_test, test_pred).tolist(),
        "history": history,
    }

    joblib.dump(vectorizer, model_dir / "tfidf_vectorizer.joblib")
    torch.save({"model_state_dict": model.state_dict(), "input_dim": X_train.shape[1]}, model_dir / "sentiment_torch_model.pt")
    with open(model_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
