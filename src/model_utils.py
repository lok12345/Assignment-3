import re
from pathlib import Path
import joblib
import torch
from torch import nn


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


class SentimentNeuralNetwork(nn.Module):
    """A compact neural network for positive/negative sentiment classification."""
    def __init__(self, input_dim: int):
        super().__init__()
        # A linear input-to-output network is similar to a single output neuron.
        self.net = nn.Linear(input_dim, 1)

    def forward(self, x):
        return self.net(x).squeeze(1)


def load_model(base_dir: Path):
    vectorizer = joblib.load(base_dir / "models" / "tfidf_vectorizer.joblib")
    checkpoint = torch.load(base_dir / "models" / "sentiment_torch_model.pt", map_location="cpu")
    model = SentimentNeuralNetwork(checkpoint["input_dim"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return vectorizer, model


def predict_sentiment(text: str, vectorizer, model):
    cleaned = clean_text(text)
    x = vectorizer.transform([cleaned]).astype("float32").toarray()
    with torch.no_grad():
        probability = torch.sigmoid(model(torch.from_numpy(x))).item()
    label = "Positive review" if probability >= 0.5 else "Negative review"
    confidence = probability if probability >= 0.5 else 1 - probability
    return label, confidence
