"""
predict.py
----------
Loads the trained model + vectorizer and exposes a simple
predict(text) function. Can also be run directly for quick
command-line testing:

    python src/predict.py "Congratulations! You won a free prize, call now!"
"""

import os
import sys
import joblib

from preprocess import clean_text

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

_model = None
_vectorizer = None


def _load():
    global _model, _vectorizer
    if _model is None or _vectorizer is None:
        _model = joblib.load(os.path.join(MODELS_DIR, "spam_model.joblib"))
        _vectorizer = joblib.load(os.path.join(MODELS_DIR, "vectorizer.joblib"))
    return _model, _vectorizer


def predict(text: str) -> dict:
    model, vectorizer = _load()
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])

    label = int(model.predict(vec)[0])

    # Not every model exposes predict_proba (e.g. LinearSVC doesn't)
    confidence = None
    if hasattr(model, "predict_proba"):
        confidence = float(model.predict_proba(vec)[0][label])
    elif hasattr(model, "decision_function"):
        import numpy as np
        score = model.decision_function(vec)[0]
        confidence = float(1 / (1 + np.exp(-score)))  # squash to 0-1 for display

    return {
        "label": "spam" if label == 1 else "ham",
        "confidence": confidence,
    }


if __name__ == "__main__":
    message = " ".join(sys.argv[1:]) or "Congratulations! You've won a free prize, call now!"
    result = predict(message)
    print(f"Message: {message}")
    print(f"Prediction: {result['label']}"
          + (f" (confidence: {result['confidence']:.2%})" if result["confidence"] is not None else ""))
