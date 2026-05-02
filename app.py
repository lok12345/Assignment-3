
import pickle
from pathlib import Path
from flask import Flask, request, render_template_string

app = Flask(__name__)
MODEL_PATH = Path("model.pkl")


def load_trained_model():
    if not MODEL_PATH.exists():
        return None
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


model = load_trained_model()


HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
    <title>ISY503 Sentiment Analysis</title>
    <style>
        body { font-family: Arial, sans-serif; background: #f4f7fb; margin: 0; padding: 0; }
        .container { max-width: 800px; margin: 60px auto; background: white; padding: 35px; border-radius: 12px; box-shadow: 0 4px 20px rgba(0,0,0,0.1); }
        h1 { color: #1f3c88; }
        textarea { width: 100%; height: 140px; padding: 12px; font-size: 16px; border-radius: 8px; border: 1px solid #bbb; }
        button { margin-top: 15px; padding: 12px 25px; font-size: 16px; background: #1f3c88; color: white; border: none; border-radius: 8px; cursor: pointer; }
        button:hover { background: #162d66; }
        .result { margin-top: 25px; padding: 18px; border-radius: 8px; font-size: 20px; font-weight: bold; }
        .positive { background: #e6f7ec; color: #167a3a; }
        .negative { background: #fdeaea; color: #b42318; }
        .warning { background: #fff4e5; color: #8a5a00; }
        .small { color: #555; font-size: 14px; }
    </style>
</head>
<body>
    <div class="container">
        <h1>Amazon Review Sentiment Analysis</h1>
        <p>This NLP application predicts whether a product review is positive or negative.</p>

        <form method="POST">
            <label><b>Enter a product review:</b></label><br><br>
            <textarea name="review" placeholder="Example: This product is excellent and works perfectly.">{{ user_text }}</textarea><br>
            <button type="submit">Analyse Sentiment</button>
        </form>

        {% if result %}
            <div class="result {{ result_class }}">{{ result }}</div>
        {% endif %}

        {% if not model_loaded %}
            <div class="result warning">Model not found. Please run: python train_model.py</div>
        {% endif %}

        <p class="small">ISY503 Intelligent Systems - NLP Final Project</p>
    </div>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def home():
    global model
    result = ""
    result_class = ""
    user_text = ""

    # Reload model if it was created after app started
    if model is None and MODEL_PATH.exists():
        model = load_trained_model()

    if request.method == "POST":
        user_text = request.form.get("review", "").strip()
        if not user_text:
            result = "Please enter a review first."
            result_class = "warning"
        elif model is None:
            result = "Model not loaded. Run python train_model.py first."
            result_class = "warning"
        else:
            prediction = model.predict([user_text])[0]
            result = prediction
            result_class = "positive" if "Positive" in prediction else "negative"

    return render_template_string(
        HTML_PAGE,
        result=result,
        result_class=result_class,
        user_text=user_text,
        model_loaded=model is not None
    )


if __name__ == "__main__":
    app.run(debug=True)
