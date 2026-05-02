"""Command-line sentiment prediction script."""
import argparse
from pathlib import Path
from model_utils import load_model, predict_sentiment


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("text", help="Review sentence to analyse")
    args = parser.parse_args()
    base_dir = Path(__file__).resolve().parents[1]
    vectorizer, model = load_model(base_dir)
    label, confidence = predict_sentiment(args.text, vectorizer, model)
    print(f"{label} (confidence: {confidence:.2%})")
