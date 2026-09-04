import json
import re
import html
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


TRAIN_PATH = Path("train.csv")
VALID_PATH = Path("valid.csv")
OUTPUT_DIR = Path("sklearn_models")
SEED = 42


def clean_text(text):
    text = html.unescape(str(text))
    text = re.sub(r"https?://\S+|www\.\S+", " <URL> ", text)
    text = re.sub(r"@\w+", " <USER> ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[\n\r\t]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def build_model():
    features = ColumnTransformer(
        transformers=[
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 3),
                    min_df=2,
                    max_features=120_000,
                    sublinear_tf=True,
                ),
                "clean_text",
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=2,
                    max_features=150_000,
                    sublinear_tf=True,
                ),
                "clean_text",
            ),
            (
                "meta",
                OneHotEncoder(handle_unknown="ignore"),
                ["source", "variety"],
            ),
        ]
    )

    return Pipeline(
        steps=[
            ("features", features),
            (
                "classifier",
                LogisticRegression(
                    C=4.0,
                    max_iter=4000,
                    random_state=SEED,
                ),
            ),
        ]
    )


def best_threshold(y_true, probability, metric="accuracy"):
    best_score = -1.0
    best_value = 0.5

    for threshold in np.arange(0.05, 0.96, 0.01):
        prediction = (probability >= threshold).astype(int)

        if metric == "f1":
            score = f1_score(y_true, prediction)
        else:
            score = accuracy_score(y_true, prediction)

        if score > best_score:
            best_score = score
            best_value = float(threshold)

    return best_value, best_score


def report_task(task_name, model, train_df, valid_df):
    model.fit(train_df, train_df[task_name])

    probability = model.predict_proba(valid_df)[:, 1]
    threshold, score = best_threshold(
        valid_df[task_name],
        probability,
        metric="accuracy",
    )
    prediction = (probability >= threshold).astype(int)

    print(f"\n[{task_name}]")
    print(f"best accuracy threshold: {threshold:.2f}")
    print(f"accuracy: {accuracy_score(valid_df[task_name], prediction):.4f}")
    print(f"f1: {f1_score(valid_df[task_name], prediction):.4f}")
    print("confusion matrix:")
    print(confusion_matrix(valid_df[task_name], prediction))
    print(classification_report(valid_df[task_name], prediction, digits=4))

    return {
        "model": model,
        "threshold": threshold,
        "validation_accuracy": float(score),
    }


def main():
    train_df = pd.read_csv(TRAIN_PATH)
    valid_df = pd.read_csv(VALID_PATH)

    for df in [train_df, valid_df]:
        df["clean_text"] = df["text"].apply(clean_text)
        df["source"] = df["source"].astype(str)
        df["variety"] = df["variety"].astype(str)

    print("Train shape:", train_df.shape)
    print("Valid shape:", valid_df.shape)
    print("\nSarcasm distribution:")
    print(valid_df["sarcasm"].value_counts(normalize=True).sort_index().round(4))

    OUTPUT_DIR.mkdir(exist_ok=True)

    results = {}
    for task_name in ["sentiment", "sarcasm"]:
        result = report_task(
            task_name,
            build_model(),
            train_df,
            valid_df,
        )
        results[task_name] = {
            "threshold": result["threshold"],
            "validation_accuracy": result["validation_accuracy"],
        }
        joblib.dump(
            result["model"],
            OUTPUT_DIR / f"{task_name}_tfidf_logreg.joblib",
        )

    with open(OUTPUT_DIR / "thresholds.json", "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("\nSaved models to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
