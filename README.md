# SMS Spam Detector

End-to-end spam/ham classifier trained on the [UCI SMS Spam Collection Dataset](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset), deployed as a small Flask web app + JSON API.

## Project structure

```
spam_detector/
├── data/                     # spam.csv goes here (downloaded, not committed)
├── models/                   # trained model, vectorizer, evaluation outputs (generated)
├── src/
│   ├── download_data.py      # pulls the dataset from Kaggle
│   ├── preprocess.py         # shared text-cleaning logic
│   ├── train.py               # trains + compares 3 models, saves the best one
│   └── predict.py             # loads saved model, exposes predict(text)
├── templates/
│   └── index.html            # web UI
├── app.py                    # Flask app (web UI + /predict API)
├── requirements.txt
└── README.md
```

## 1. Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Get the dataset

**Option A — Kaggle API (recommended, scriptable):**
1. Create a free Kaggle account, go to *Account → API → Create New Token*. This downloads `kaggle.json`.
2. Put it at `~/.kaggle/kaggle.json` (Mac/Linux) or `C:\Users\<you>\.kaggle\kaggle.json` (Windows).
3. Run:
   ```bash
   python src/download_data.py
   ```

**Option B — Manual download:**
1. Go to https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset
2. Download `spam.csv` and place it in `data/spam.csv`.

## 3. Train the model

```bash
python src/train.py
```

This will:
- Clean and vectorize the text (TF-IDF)
- Train and compare **Multinomial Naive Bayes**, **Logistic Regression**, and **Linear SVM**
- Print accuracy / precision / recall / F1 for each
- Save the best model to `models/spam_model.joblib`, the vectorizer to `models/vectorizer.joblib`, plus a confusion matrix plot and comparison CSV

## 4. Quick CLI test

```bash
python src/predict.py "Congratulations! You've won a free prize, call now!"
```

## 5. Run the app (deployment)

```bash
python app.py
```

Open **http://127.0.0.1:5000** for the web UI, or call the API directly:

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Free entry! Text WIN to 80085 now!!"}'
```

Response:
```json
{"label": "spam", "confidence": 0.97}
```

## Next steps / stretch goals
- Swap TF-IDF for embeddings (sentence-transformers) for better generalization
- Add a `/health` endpoint and containerize with Docker for real deployment
- Add authentication + rate limiting before exposing the API publicly
- Track experiments with MLflow if you compare more models later
