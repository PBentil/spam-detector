"""
app.py
------
Flask web app + JSON API serving the trained spam classifier.

Run:
    python app.py
Then open http://127.0.0.1:5000 in your browser.

API usage:
    POST /predict
    Content-Type: application/json
    Body: {"text": "your message here"}

    Response:
    {"label": "spam", "confidence": 0.97}
"""

import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from flask import Flask, request, jsonify, render_template
from predict import predict

app = Flask(__name__)


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict_route():
    # Support both form submissions (from the web UI) and JSON (API clients)
    if request.is_json:
        data = request.get_json(silent=True) or {}
        text = data.get("text", "")
    else:
        text = request.form.get("text", "")

    if not text or not text.strip():
        return jsonify({"error": "No text provided"}), 400

    try:
        result = predict(text)
    except FileNotFoundError:
        return jsonify({
            "error": "Model not found. Run 'python src/train.py' first to train and save the model."
        }), 500

    if request.is_json:
        return jsonify(result)

    return render_template("index.html", text=text, result=result)


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
