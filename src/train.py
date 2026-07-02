"""
train.py
--------
Loads data/spam.csv, cleans the text, trains several classifiers,
evaluates them, and saves the best-performing model + vectorizer
to models/ so app.py can serve it.

Run:
    python src/train.py
"""

import os
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from preprocess import clean_text

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "spam.csv")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


def load_data(path=DATA_PATH):
    # The Kaggle CSV is latin-1 encoded and has extra unnamed columns
    df = pd.read_csv(path, encoding="latin-1")
    df = df[["v1", "v2"]]
    df.columns = ["label", "text"]
    df["label"] = df["label"].map({"ham": 0, "spam": 1})
    df = df.dropna(subset=["label", "text"]).reset_index(drop=True)
    return df


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)

    print("Loading data...")
    df = load_data()
    print(f"  {len(df)} messages | spam={df['label'].sum()} ham={(df['label']==0).sum()}")

    print("Cleaning text...")
    df["clean_text"] = df["text"].apply(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )

    print("Vectorizing (TF-IDF)...")
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    candidates = {
        "MultinomialNB": MultinomialNB(),
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "LinearSVC": LinearSVC(class_weight="balanced"),
    }

    results = []
    best_model, best_name, best_f1 = None, None, -1

    print("\nTraining & evaluating models...")
    for name, model in candidates.items():
        model.fit(X_train_vec, y_train)
        preds = model.predict(X_test_vec)

        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds)
        rec = recall_score(y_test, preds)
        f1 = f1_score(y_test, preds)

        results.append({"model": name, "accuracy": acc, "precision": prec, "recall": rec, "f1": f1})
        print(f"  {name:20s} acc={acc:.4f}  precision={prec:.4f}  recall={rec:.4f}  f1={f1:.4f}")

        if f1 > best_f1:
            best_model, best_name, best_f1 = model, name, f1

    print(f"\nBest model: {best_name} (f1={best_f1:.4f})")

    # Detailed report + confusion matrix for the winning model
    preds = best_model.predict(X_test_vec)
    print("\nClassification report (best model):")
    print(classification_report(y_test, preds, target_names=["ham", "spam"]))

    cm = confusion_matrix(y_test, preds)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["ham", "spam"], yticklabels=["ham", "spam"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion Matrix - {best_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(MODELS_DIR, "confusion_matrix.png"))
    print(f"Saved confusion matrix plot to models/confusion_matrix.png")

    # Save comparison table
    pd.DataFrame(results).to_csv(os.path.join(MODELS_DIR, "model_comparison.csv"), index=False)

    # Persist best model + vectorizer for the app to use
    joblib.dump(best_model, os.path.join(MODELS_DIR, "spam_model.joblib"))
    joblib.dump(vectorizer, os.path.join(MODELS_DIR, "vectorizer.joblib"))
    with open(os.path.join(MODELS_DIR, "best_model_name.txt"), "w") as f:
        f.write(best_name)

    print(f"\nSaved model + vectorizer to {MODELS_DIR}/")
    print("Done. Run the app with:  python app.py")


if __name__ == "__main__":
    main()
