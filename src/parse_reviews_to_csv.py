"""Convert original .review files into one CSV dataset."""
from pathlib import Path
from bs4 import BeautifulSoup
import pandas as pd
import re

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"
OUTPUT = BASE_DIR / "data" / "amazon_reviews_4_categories.csv"

FILE_LABELS = {
    "positive.review": "positive",
    "negative.review": "negative",
    "positive(1).review": "positive",
    "negative(1).review": "negative",
    "positive(2).review": "positive",
    "negative(2).review": "negative",
    "positive(3).review": "positive",
    "negative(3).review": "negative",
}

def text_of(node, tag):
    found = node.find(tag)
    return found.get_text(" ", strip=True) if found else ""

def normalise_spaces(value: str) -> str:
    return re.sub(r"\s+", " ", str(value)).strip()

rows = []
for filename, label in FILE_LABELS.items():
    file_path = RAW_DIR / filename
    if not file_path.exists():
        print(f"Skipping missing file: {filename}")
        continue
    soup = BeautifulSoup(file_path.read_text(errors="ignore"), "html.parser")
    for review in soup.find_all("review"):
        review_text = normalise_spaces(text_of(review, "review_text"))
        if not review_text:
            continue
        rows.append({
            "category": text_of(review, "product_type"),
            "rating": text_of(review, "rating"),
            "title": text_of(review, "title"),
            "review_text": review_text,
            "sentiment": label,
        })

df = pd.DataFrame(rows)
df["word_count"] = df["review_text"].str.split().str.len()
df = df.drop_duplicates(subset=["review_text", "sentiment"])
df = df[(df["word_count"] >= 5) & (df["word_count"] <= 1200)].copy()
df["label"] = df["sentiment"].map({"negative": 0, "positive": 1})
df.to_csv(OUTPUT, index=False)
print(f"Saved {len(df)} rows to {OUTPUT}")
